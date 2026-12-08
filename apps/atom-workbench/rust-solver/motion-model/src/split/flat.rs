//! The split on the new path's node (spec `12_structure_fold.md` §6.2; B13): the targets laid once at model build by
//! integer beats (`lay_split`, the plan's jump elements regrouped by part and the new slots and elements registered),
//! and the per-node work (`split_into_flat`) that only fills numbers.
//!
//! A product's target never is a cell it reads: P_k holds between-parts cells only, and a product S_k V_k′ or V_k′ S_k
//! that would not land inside a group (three parts or more: a ← b ← c over three of them; or one group's states a
//! beat off their offsets) is not laid -- every element outside the groups is zero after the split, and that product
//! is the reduction's next order.

use super::{Dressing, Split, SplitLayout};
use crate::fold::{FoldPlan, JumpElement};
use crate::node::flat::{Node, NodeLayout};
use motion_core::{larger, Vec3, Work, C64, COMPLEX, DIVISION, MOVED};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// B13's layout (spec §6.2): the split's targets by integer beats, on the plan's own slots (module `split`
/// documentation, "On the model's own beats"). `folded` the slots with elements between parts (`certify`, every one
/// folded); `gone` the dropped beats: a product is written where Ω_k + Ω_k′ is a slot and not a dropped beat (no
/// generator term is on one), a dressing where Ω_m + Ω_k is a slot (a channel's component may lie on any beat), the
/// dressed decay where the layout's decay pairs have a slot (`layout_of_plan`); what lands elsewhere is not written,
/// its error the model-error reading's. `state_waves` per state of P its wave K_a, with the beats' waves the entries'
/// q (`SplitLayout::waves`). Changes the plan: the dressings' new jump elements added and every jump element
/// regrouped by (channel, axis, slot, column's part, row, column) (`FoldPlan::relay_jumps`); no slot added.
/// Precondition: `split.split`; `plan` settled (`compact_slots`), the plan `certify` read. Guarantee: the value cells
/// the products write (for the layout's clears), the rest in `split.layout`. Work: none counted (once per model).
pub fn lay_split(split: &mut Split, plan: &mut FoldPlan, folded: &[usize], gone: &[Vec<i32>], state_waves: &[Vec3], hbar_over_mass: f64) -> Vec<u32> {
    let n = plan.k.len();
    let n2 = n * n;
    let part = split.part.clone();
    let mut place = vec![usize::MAX; 64];
    for (i, &x) in plan.k.iter().enumerate() {
        place[x] = i;
    }
    // The folded generator cells per slot (the list `certify` made).
    let by_slot = split.cells.clone();
    // A product is laid where its target lies inside a group (module documentation).
    let groups = split.groups.clone();
    let slot_beats: Vec<Vec<i64>> = plan.beats.iter().map(|b| b.coordinates.iter().map(|&x| x as i64).collect()).collect();
    let is_inside = |slot: u32, a: u16, c: u16| groups.inside(a as usize, c as usize, &slot_beats[slot as usize]);
    let between: Vec<u32> = by_slot.iter().chain(&split.small).flat_map(|(&slot, cells)| cells.iter().map(move |&(r, c)| (slot * n2 + r as usize * n + c as usize) as u32)).collect();
    let mut lay = SplitLayout { between, hbar_over_mass, ..SplitLayout::default() };
    // P_k for the folded slots; S's entries in that order, each with its wave q.
    let mut s_index: BTreeMap<(usize, u16, u16), u32> = BTreeMap::new();
    for &k in folded {
        let cells = &by_slot[&k];
        for &(r, c) in cells {
            let next = s_index.len() as u32;
            s_index.insert((lay.folded.len(), r, c), next);
            let (ka, kb, kk) = (state_waves[r as usize], state_waves[c as usize], plan.beats[k].wave);
            lay.waves.push(std::array::from_fn(|i| ka[i] - kb[i] + kk[i]));
        }
        lay.folded.push((k as u32, cells.clone()));
    }
    // The plan's slot of Ω_x + Ω_y, none where the plan has none; for a product (`generator`) none on a dropped beat.
    let add = |plan: &FoldPlan, x: usize, y: usize, generator: bool| -> Option<u32> {
        let (bx, by) = (&plan.beats[x], &plan.beats[y]);
        let lab: Vec<i32> = bx.coordinates.iter().zip(&by.coordinates).map(|(a, b)| a + b).collect();
        if generator && gone.contains(&lab) {
            return None;
        }
        plan.beats.iter().position(|b| b.coordinates == lab).map(|s| s as u32)
    };
    // The products ½(S_k V_k′ − V_k′ S_k) on κ(k, k′).
    let mut cells: Vec<u32> = Vec::new();
    for (fk, (k, pk)) in lay.folded.clone().iter().enumerate() {
        for (fk2, (k2, pk2)) in lay.folded.clone().iter().enumerate() {
            let Some(target) = add(plan, *k as usize, *k2 as usize, true) else { continue };
            lay.products.push((fk as u32, fk2 as u32, target));
            let base = target * n2 as u32;
            // S_k V_k′: (a, b) of P_k with (b, c) of P_k′ → (a, c).
            for &(a, b) in pk {
                let si = s_index[&(fk, a, b)];
                for &(b2, c) in pk2.iter().filter(|e| e.0 == b && is_inside(target, a, e.1)) {
                    let t = base + a as u32 * n as u32 + c as u32;
                    lay.product_terms.push((t, si, *k2 * n2 as u32 + b2 as u32 * n as u32 + c as u32, 0.5));
                    cells.push(t);
                }
            }
            // −V_k′ S_k: (x, z) of P_k′ with (z, y) of P_k → (x, y).
            for &(x, z) in pk2 {
                for &(z2, y) in pk.iter().filter(|e| e.0 == z && is_inside(target, x, e.1)) {
                    let si = s_index[&(fk, z2, y)];
                    let t = base + x as u32 * n as u32 + y as u32;
                    lay.product_terms.push((t, si, *k2 * n2 as u32 + x as u32 * n as u32 + z as u32, -0.5));
                    cells.push(t);
                }
            }
        }
    }
    // The dressings L_m·S_k on Ω_m + Ω_k: per source element (b, c) of component (channel, axis, m) and entry (c, a) of
    // S_k, the target (b, a) on (channel, axis, m + k).
    type Key = ([i64; 2], u8, u32, u32, u32);
    let key_of = |e: &JumpElement| -> Key { (e.channel, e.axis, e.slot, e.b, e.a) };
    let mut elements: BTreeMap<Key, (Option<usize>, JumpElement)> = BTreeMap::new();
    for (i, e) in plan.jump_elements.iter().enumerate() {
        elements.insert(key_of(e), (Some(i), e.clone()));
    }
    let originals = plan.jump_elements.clone();
    let mut dressing: Vec<(Key, usize, u32)> = Vec::new();
    let mut slots_done: BTreeMap<(u32, u32), Option<u32>> = BTreeMap::new();
    for (i, e) in originals.iter().enumerate() {
        for (fk, (k, pk)) in lay.folded.iter().enumerate() {
            let c = place[e.a as usize] as u16;
            for &(c2, a) in pk.iter().filter(|x| x.0 == c) {
                let slot = match slots_done.get(&(e.slot, fk as u32)) {
                    Some(&s) => s,
                    None => {
                        let s = add(plan, e.slot as usize, *k as usize, false);
                        slots_done.insert((e.slot, fk as u32), s);
                        if let Some(s) = s {
                            lay.dressings.push((e.slot, fk as u32, s));
                        }
                        s
                    }
                };
                let Some(slot) = slot else { continue };
                let a_state = plan.k[a as usize] as u32;
                let key: Key = (e.channel, e.axis, slot, e.b, a_state);
                elements.entry(key).or_insert_with(|| (None, JumpElement { a: a_state, slot, ..e.clone() }));
                dressing.push((key, i, s_index[&(fk, c2, a)]));
            }
        }
    }
    // Regroup by (channel, axis, slot, column's part, row, column).
    let mut order: Vec<(([i64; 2], u8, u32, u32, u32, u32), Key)> = elements.keys().map(|k| ((k.0, k.1, k.2, part[place[k.4 as usize]], k.3, k.4), *k)).collect();
    order.sort();
    let mut new_index: BTreeMap<Key, u32> = BTreeMap::new();
    let mut list = Vec::with_capacity(order.len());
    let mut map = vec![u32::MAX; originals.len()];
    for (i, (_, key)) in order.iter().enumerate() {
        new_index.insert(*key, i as u32);
        let (old, e) = &elements[key];
        if let Some(o) = old {
            map[*o] = i as u32;
        }
        list.push(e.clone());
    }
    lay.dressing = Dressing::new(dressing.iter().map(|(key, src, si)| (new_index[key], map[*src], *si)).collect());
    plan.relay_jumps(list, &map);
    // The most terms on one product target and on one dressing target (`carry_deviation`'s sums).
    let crowd = |targets: &mut dyn Iterator<Item = u32>| -> u32 {
        let mut count: BTreeMap<u32, u32> = BTreeMap::new();
        for t in targets {
            *count.entry(t).or_default() += 1;
        }
        count.into_values().max().unwrap_or(0)
    };
    lay.crowd = [crowd(&mut lay.product_terms.iter().map(|t| t.0)), crowd(&mut dressing.iter().map(|(key, _, _)| new_index[key]))];
    cells.sort_unstable();
    cells.dedup();
    split.layout = lay;
    cells
}

thread_local! {
    /// The split's per-node scratch: S and ∇S per entry, S and ∇S spread for the dressing's products (`spread_s`), the
    /// dressing's sources that are also its targets before the dressing (their L and ∇L, `Dressing::copied`).
    #[allow(clippy::type_complexity)]
    static SCRATCH: RefCell<(Vec<C64>, Vec<[C64; 3]>, Vec<[f64; 20]>, Vec<[C64; 4]>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}
thread_local! {
    /// The split's diagonal per node: d_a and its three gradients ∂_id_a (4n numbers, [d | ∂_xd | ∂_yd | ∂_zd]), sized by
    /// the node and kept from node to node.
    static DIAGONAL: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Per node the S entries' largest numbers `carry_deviation` reads: |S|, |∇S| (the largest axis), |δS|, |δ∇S|,
/// |S| + |δS|, |∇S| + |δ∇S|, and of the folded V (the products' second factors) |V| and |∇V|.
#[derive(Clone, Copy, Default)]
struct Largest {
    s: f64,
    g: f64,
    ds: f64,
    dgs: f64,
    s_ds: f64,
    g_dgs: f64,
    v: f64,
    grad_v: f64,
}

/// The node's deviation [x_pop, x_T] carried through S (module `split` documentation). The maker's contract, on the
/// sizes `most` = [[generator value, gradient], [jump value, gradient]] it read them against (`13_node.md` §4): every
/// value within x_pop·most of its kind (x_pop = tail_r + interp[0] + …), every gradient within x_T·most (x_T's
/// interp[1] is the gradients' bound). So δ_H = x_pop·most_H, δ_L = x_pop·most_L on values, δ_G = x_T·most_G,
/// δ_∇L = x_T·most_∇L on gradients. Per entry (its V and both diagonals moved; ∇S = (∇V − S∇(d_a − d_b))/den, |∇d| ≤ most_G):
///   |δS| ≤ (δ_H + 2|S|δ_H)/(|den| − 2δ_H),
///   |δ∇S| ≤ (δ_G + 2(|S| + |δS|)δ_G + 2|δS|most_G + 2|∇S|δ_H)/(|den| − 2δ_H)   (∞ where |den| ≤ 2δ_H)
/// (`entry_moves`). A product term moves its target by ½(|δS||V| + (|S| + |δS|)δ_H) in value and ½(|δ∇S||V| + (|∇S| +
/// |δ∇S|)δ_H + |δS||∇V| + (|S| + |δS|)δ_G) in gradient; a dressing term by δ_L|S| + (|L| + δ_L)|δS| in value and
/// δ_∇L(|S| + |δS|) + |∇L||δS| + δ_L(|∇S| + |δ∇S|) + |L||δ∇S| in gradient. Each bounded by the node's largest numbers
/// (`Largest`; |L| ≤ most_L, |∇L| ≤ most_∇L) times the most terms on one target (`SplitLayout::crowd`): a bound on every
/// target's sum, at O(entries) per node. x_pop′ = x_pop + the largest value move over its kind's most; x_T′ = x_T +
/// the largest of every move over its kind's most (x_T also reads values: tail_f). Work: counted by the caller.
fn carry_deviation(crowd: [u32; 2], m: &Largest, most: [[f64; 2]; 2], x: [f64; 2]) -> [f64; 2] {
    let [[most_h, most_g], [most_l, most_gl]] = most;
    let (dh, dl, dg, dgl) = (x[0] * most_h, x[0] * most_l, x[1] * most_g, x[1] * most_gl);
    let (cp, cd) = (crowd[0] as f64, crowd[1] as f64);
    let product = [cp * 0.5 * (m.ds * m.v + m.s_ds * dh), cp * 0.5 * (m.dgs * m.v + m.g_dgs * dh + m.ds * m.grad_v + m.s_ds * dg)];
    let dressing = [cd * (dl * m.s + (most_l + dl) * m.ds), cd * (dgl * m.s_ds + most_gl * m.ds + dl * m.g_dgs + most_l * m.dgs)];
    let of = |move_: f64, most: f64| -> f64 { if most > 0.0 && move_ > 0.0 { move_ / most } else { 0.0 } };
    let values = larger(of(product[0], most_h), of(dressing[0], most_l));
    let gradients = larger(of(product[1], most_g), of(dressing[1], most_gl));
    [x[0] + values, x[1] + larger(values, gradients)]
}

/// One entry's |δS| and |δ∇S| (`carry_deviation`) from |den|, |S|, |∇S| and the deviations δ_H, δ_G, most_G.
fn entry_moves(den: f64, s: f64, g: f64, (dh, dg, most_g): (f64, f64, f64)) -> (f64, f64) {
    if den > 2.0 * dh {
        let ds = (dh + 2.0 * s * dh) / (den - 2.0 * dh);
        (ds, (dg + 2.0 * (s + ds) * dg + 2.0 * ds * most_g + 2.0 * g * dh) / (den - 2.0 * dh))
    } else {
        (f64::INFINITY, f64::INFINITY)
    }
}

/// The split applied to a node in place (spec §6.2; owner "拆块的二阶项与缀饰"), only filling numbers on the targets
/// `lay_split` laid. Precondition: `split.split`; `node` of this model's split layout, written up to −θ, its deviation
/// set, and without its decay. Guarantee: S_k = V_k/den + i(v·∇S⁰_k)/den, den = d_a − d_b − Ω_k + q·v (v the node's
/// velocity (ħ/m)κ, q the entry's wave, `SplitLayout::waves`), and ∇S_k = ∇S⁰_k by §6.2 on every folded beat;
/// ½(S_k V_k′ − V_k′ S_k) on κ(k, k′) with the product rule's gradient; every between-parts element zero (all slots, all
/// gradients); the channels dressed L′ = L(1 − S), ∇L′ = ∇L(1 − S) − L∇S, given per (class, part) by the layout; the
/// node's deviation carried through S (`carry_deviation`) on `most` = [[generator value, gradient], [jump value,
/// gradient]]: the sizes the node's maker read its deviation against (the table node's `most`; the point fold's own),
/// so that x·most is the absolute bound the maker guarantees; the decay Γ′ = Σ (L′_c P_b)†(L′_c P_b) made once
/// (`Node::finish_decay` on the layout's per-part pairs). Work: counted.
pub fn split_into_flat(split: &Split, layout: &NodeLayout, node: &mut Node, most: [[f64; 2]; 2]) -> Work {
    assert!(split.split, "split_into on a model that does not split");
    let lay = &split.layout;
    let n = layout.n;
    let n2 = n * n;
    let sn2 = layout.beats.len() * n2;
    let mut count = 0usize;
    let carry = node.deviation != [0.0; 2];
    let deviation = (most[0][0] * node.deviation[0], most[0][1] * node.deviation[1], most[0][1]);
    let mut largest = Largest::default();
    SCRATCH.with(|scratch| DIAGONAL.with(|diagonal| {
        let mut diagonal = diagonal.borrow_mut();
        diagonal.clear();
        diagonal.extend((0..4).flat_map(|i| (0..n).map(move |a| (i, a))).map(|(i, a)| node.elements[i * sn2 + a * n + a].re));
        let (d, dd) = diagonal.split_at(n);
        let dd: [&[f64]; 3] = std::array::from_fn(|i| &dd[i * n..(i + 1) * n]);
        let mut scratch = scratch.borrow_mut();
        let (s, ds, spread, copies) = &mut *scratch;
        s.clear();
        ds.clear();
        let v: Vec3 = node.kappa.map(|x| lay.hbar_over_mass * x);
        let mut entry = 0usize;
        for (k, cells) in &lay.folded {
            let omega = layout.beats[*k as usize].value;
            let base = *k as usize * n2;
            for &(a, b) in cells {
                let (a, b) = (a as usize, b as usize);
                let cell = base + a * n + b;
                let q = lay.waves[entry];
                entry += 1;
                // The denominator in the step's frame: d_a − d_b − Ω_k + q·v.
                let denominator = d[a] - d[b] - omega + q[0] * v[0] + q[1] * v[1] + q[2] * v[2];
                let inv = 1.0 / denominator;
                let s0 = node.elements[cell].scale(inv);
                let grad: [C64; 3] = std::array::from_fn(|i| (node.elements[(1 + i) * sn2 + cell] - s0.scale(dd[i][a] - dd[i][b])).scale(inv));
                // The iṠ term: S⁰ moves along the path at v·∇S⁰, i(v·∇S⁰)/den.
                let along = grad[0].scale(v[0]) + grad[1].scale(v[1]) + grad[2].scale(v[2]);
                let sab = s0 + C64::new(-along.im, along.re).scale(inv);
                s.push(sab);
                ds.push(grad);
                if carry {
                    let axis = |z: [C64; 3]| z.iter().map(|w| w.norm_sqr()).fold(0.0, larger).sqrt();
                    let (sm, gm) = (sab.norm_sqr().sqrt(), axis(grad));
                    let (ds, dgs) = entry_moves(denominator.abs(), sm, gm, deviation);
                    let m = &mut largest;
                    (m.s, m.g, m.ds, m.dgs) = (larger(m.s, sm), larger(m.g, gm), larger(m.ds, ds), larger(m.dgs, dgs));
                    (m.s_ds, m.g_dgs) = (larger(m.s_ds, sm + ds), larger(m.g_dgs, gm + dgs));
                    m.v = larger(m.v, node.elements[cell].norm_sqr().sqrt());
                    m.grad_v = larger(m.grad_v, axis([node.elements[sn2 + cell], node.elements[2 * sn2 + cell], node.elements[3 * sn2 + cell]]));
                }
            }
        }
        count += s.len() * 16;
        if carry {
            node.deviation = carry_deviation(lay.crowd, &largest, most, node.deviation);
            count += 12 * s.len();
        }
        for &(t, si, v, sign) in &lay.product_terms {
            let (t, si, v) = (t as usize, si as usize, v as usize);
            let (sv, vv) = (s[si], node.elements[v]);
            node.elements[t] += (sv * vv).scale(sign);
            for i in 0..3 {
                let g = ds[si][i] * vv + sv * node.elements[(1 + i) * sn2 + v];
                node.elements[(1 + i) * sn2 + t] += g.scale(sign);
            }
        }
        count += lay.product_terms.len() * 8;
        for &c in &lay.between {
            for i in 0..4 {
                node.elements[i * sn2 + c as usize] = C64::ZERO;
            }
        }
        spread_s((s, ds), spread);
        dress(&lay.dressing, spread, copies, (&mut node.jump, &mut node.jump_grad));
        count += lay.dressing.len() * 7;
    }));
    let w = Work(COMPLEX * count as f64 + DIVISION * lay.waves.len() as f64 + MOVED * (4 * lay.between.len() + 2 * node.jump.len()) as f64);
    node.work += w;
    w + node.finish_decay()
}

/// Per S entry its numbers as the dressing's products take them as their second factor (`dress`), the real and
/// imaginary parts each spread over the lanes they multiply: S's (four lanes each), (∇₀S, ∇₁S)'s, ∇₂S's (two lanes
/// each).
fn spread_s((s, ds): (&[C64], &[[C64; 3]]), out: &mut Vec<[f64; 20]>) {
    out.clear();
    out.extend(s.iter().zip(ds).map(|(&v, d)| {
        let mut x = [0.0; 20];
        let spread = [[v.re; 4], [v.im; 4], [d[0].re, d[0].re, d[1].re, d[1].re], [d[0].im, d[0].im, d[1].im, d[1].im], [d[2].re, d[2].re, d[2].im, d[2].im]];
        for (k, w) in spread.into_iter().enumerate() {
            x[4 * k..4 * k + 4].copy_from_slice(&w);
        }
        x
    }));
}

/// The dressing L′ = L(1 − S), ∇L′ = ∇L(1 − S) − L∇S on the node's jumps (`jump`, `jump_grad`), term by term in the
/// layout's order: per term (target, source, S entry) jump[t] −= L·S and jump_grad[t][i] −= ∇_iL·S + L·∇_iS, every
/// source's L and ∇L as before the dressing -- read in place where no term writes it, from a copy (`copies`) where one
/// does (`Dressing::copied`). Per run of terms on one source its numbers loaded and arranged once; S from `spread`
/// (`spread_s`). The four complex numbers of a term two to a vector: a product (a.re·b.re − a.im·b.im, a.im·b.re +
/// a.re·b.im) by two multiplications and one `addsub`, no fused multiply-add -- the same roundings as `C64`'s product (a
/// sum's two numbers commute exactly), L·∇₂S alone on half a vector; each target's sums and differences in the same
/// order as the scalar loop: same bits. Precondition: `spread` S's entries spread; `jump`, `jump_grad` of the layout
/// the dressing was laid on (its indices checked once at `Dressing::new`, the lengths here).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
fn dress(d: &Dressing, spread: &[[f64; 20]], copies: &mut Vec<[C64; 4]>, (jump, jump_grad): (&mut [C64], &mut [[C64; 3]])) {
    use std::arch::x86_64::*;
    assert!(jump_grad.len() == jump.len() && d.jumps <= jump.len() && d.entries <= spread.len());
    copies.clear();
    copies.extend(d.copied.iter().map(|&i| {
        let (l, g) = (jump[i as usize], jump_grad[i as usize]);
        [l, g[0], g[1], g[2]]
    }));
    #[inline(always)]
    unsafe fn product(a: __m256d, ax: __m256d, br: *const f64, bi: *const f64) -> __m256d {
        _mm256_addsub_pd(_mm256_mul_pd(a, _mm256_loadu_pd(br)), _mm256_mul_pd(ax, _mm256_loadu_pd(bi)))
    }
    let (jv, jg) = (jump.as_mut_ptr() as *mut f64, jump_grad.as_mut_ptr() as *mut f64);
    let (cp, sp) = (copies.as_ptr() as *const f64, spread.as_ptr() as *const f64);
    let mut start = 0usize;
    // SAFETY: every index within its slice (checked at `Dressing::new` against `d.jumps`, `d.entries`, `copied`'s
    // length; the lengths asserted above); a source read in place is no term's target, so no write here aliases it;
    // C64 is two f64, re first (`repr(C)`), [C64; 3] six; AVX2 in the build.
    unsafe {
        for &(src, copy, end) in &d.runs {
            let (l, g) = if copy == u32::MAX {
                (jv.add(2 * src as usize) as *const f64, jg.add(6 * src as usize) as *const f64)
            } else {
                let c = cp.add(8 * copy as usize);
                (c, c.add(2))
            };
            let ll = _mm256_broadcast_pd(&*(l as *const __m128d));
            let llx = _mm256_permute_pd(ll, 0b0101);
            let g01 = _mm256_loadu_pd(g);
            let g01x = _mm256_permute_pd(g01, 0b0101);
            let lg2 = _mm256_set_m128d(_mm_loadu_pd(l), _mm_loadu_pd(g.add(4)));
            let lg2x = _mm256_permute_pd(lg2, 0b0101);
            for &(t, si) in &d.terms_of_runs[start..end as usize] {
                let b = sp.add(20 * si as usize);
                // ∇_0, ∇_1: ∇L·S + L·∇S
                let d01 = _mm256_add_pd(product(g01, g01x, b, b.add(4)), product(ll, llx, b.add(8), b.add(12)));
                // ∇_2 and the value: (∇_2L·S, L·S), then ∇_2's + L·∇_2S
                let p = product(lg2, lg2x, b, b.add(4));
                let q = _mm_addsub_pd(_mm_mul_pd(_mm256_castpd256_pd128(ll), _mm_loadu_pd(b.add(16))), _mm_mul_pd(_mm256_castpd256_pd128(llx), _mm_loadu_pd(b.add(18))));
                let d2 = _mm_add_pd(_mm256_castpd256_pd128(p), q);
                let tg = jg.add(6 * t as usize);
                _mm256_storeu_pd(tg, _mm256_sub_pd(_mm256_loadu_pd(tg), d01));
                _mm_storeu_pd(tg.add(4), _mm_sub_pd(_mm_loadu_pd(tg.add(4)), d2));
                let tv = jv.add(2 * t as usize);
                _mm_storeu_pd(tv, _mm_sub_pd(_mm_loadu_pd(tv), _mm256_extractf128_pd(p, 1)));
            }
            start = end as usize;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `dress` gives the scalar loop's numbers to the bit, every source as before the dressing: targets hit by several
    /// terms, in and out of order; sources that are targets too and sources that are not; runs on one source.
    #[test]
    fn split_dress_is_the_scalar_loop() {
        let z = |k: usize| C64::new(((k * 7919) % 101) as f64 / 50.0 - 1.0, ((k * 104729) % 97) as f64 / 48.0 - 1.0);
        let three = |k: usize| [z(k), z(k + 1), z(k + 2)];
        let (nj, ns) = (16usize, 7usize);
        let start: Vec<C64> = (0..nj).map(|i| z(3 * i)).collect();
        let start_grad: Vec<[C64; 3]> = (0..nj).map(|i| three(200 + 5 * i)).collect();
        let s: Vec<C64> = (0..ns).map(|i| z(500 + 7 * i)).collect();
        let ds: Vec<[C64; 3]> = (0..ns).map(|i| three(700 + 3 * i)).collect();
        let terms: Vec<(u32, u32, u32)> = (0..40u32).map(|k| ((k * 5) % 11, ((k / 3) * 7 + 1) % nj as u32, (k * 2) % ns as u32)).collect();
        let (mut want, mut want_grad) = (start.clone(), start_grad.clone());
        for &(t, src, si) in &terms {
            let (t, src, si) = (t as usize, src as usize, si as usize);
            let (l, sv) = (start[src], s[si]);
            want[t] -= l * sv;
            for i in 0..3 {
                want_grad[t][i] -= start_grad[src][i] * sv + l * ds[si][i];
            }
        }
        let d = Dressing::new(terms);
        assert!(!d.copied.is_empty() && d.copied.len() < d.runs.len());
        let mut spread = Vec::new();
        spread_s((&s, &ds), &mut spread);
        let (mut jump, mut jump_grad) = (start.clone(), start_grad.clone());
        dress(&d, &spread, &mut Vec::new(), (&mut jump, &mut jump_grad));
        let bits = |x: &C64| (x.re.to_bits(), x.im.to_bits());
        assert!(jump.iter().zip(&want).all(|(a, b)| bits(a) == bits(b)));
        assert!(jump_grad.iter().zip(&want_grad).all(|(a, b)| a.iter().zip(b).all(|(a, b)| bits(a) == bits(b))));
    }
}
