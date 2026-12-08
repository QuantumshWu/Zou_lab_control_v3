//! The split on the new path's node (spec `12_structure_fold.md` §6.2; B13): the targets laid once at model build by
//! integer beats (`lay_split`, the plan's jump elements regrouped by part and the new slots and elements registered),
//! and the per-node work (`split_into_flat`) that only fills numbers.
//!
//! A product's target never is a cell it reads: P_k holds between-parts cells only, and a product S_k V_k′ or V_k′ S_k
//! that would not land inside a group (three parts or more: a ← b ← c over three of them; or one group's states a
//! beat off their offsets) is not laid -- every element outside the groups is zero after the split, and that product
//! is the reduction's next order.

use super::{lay_matrix, Split, SplitLayout};
use crate::fold::FoldPlan;
use crate::node::flat::{Node, NodeLayout};
use motion_core::{larger, Vec3, Work, C64, COMPLEX, DIVISION, MOVED};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// B13's layout (spec §6.2): the split's targets by integer beats, on the plan's own slots (module `split`
/// documentation, "On the model's own beats"). `folded` the slots with elements between parts (`certify`, every one
/// folded); `gone` the dropped beats: a product is written where Ω_k + Ω_k′ is a slot and not a dropped beat (no
/// generator term is on one), the dressed decay on the slots it reaches (`lay_matrix`); what lands elsewhere is not
/// written, its error the model-error reading's. `state_waves` per state of P its wave K_a, with the beats' waves the entries'
/// q (`SplitLayout::waves`). Changes the plan: every jump element regrouped by (channel, axis, slot, column's
/// part, row, column) (`FoldPlan::relay_jumps`); no element and no slot added.
/// Precondition: `split.split`; `plan` settled (`compact_slots`), the plan `certify` read. Guarantee: the value cells
/// the products and the dressed decay write (for the layout's clears), the rest in `split.layout`. Work: none counted (once per model).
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
    // The jump elements regrouped by (channel, axis, slot, column's part, row, column): no element added (the
    // channels are dressed on the state, `MatrixDecay`).
    let mut order: Vec<(([i64; 2], u8, u32, u32, u32, u32), usize)> = plan.jump_elements.iter().enumerate().map(|(i, e)| ((e.channel, e.axis, e.slot, part[place[e.a as usize]], e.b, e.a), i)).collect();
    order.sort();
    let mut map = vec![u32::MAX; order.len()];
    let mut list = Vec::with_capacity(order.len());
    for (new, (_, old)) in order.iter().enumerate() {
        map[*old] = new as u32;
        list.push(plan.jump_elements[*old].clone());
    }
    plan.relay_jumps(list, &map);
    // The elements of L·S per target (channel, axis, beat of L's slot plus S's, row, column): their numbers on one.
    let mut dressed: BTreeMap<([i64; 2], u8, Vec<i32>, u32, u16), u32> = BTreeMap::new();
    for e in &plan.jump_elements {
        for (k, pk) in &lay.folded {
            let beat: Vec<i32> = plan.beats[e.slot as usize].coordinates.iter().zip(&plan.beats[*k as usize].coordinates).map(|(a, b)| a + b).collect();
            for &(_, a) in pk.iter().filter(|x| x.0 as usize == place[e.a as usize]) {
                *dressed.entry((e.channel, e.axis, beat.clone(), e.b, a)).or_default() += 1;
            }
        }
    }
    // The most terms on one product target and on one element of L·S (`carry_deviation`'s sums).
    let mut count: BTreeMap<u32, u32> = BTreeMap::new();
    for t in &lay.product_terms {
        *count.entry(t.0).or_default() += 1;
    }
    lay.crowd = [count.into_values().max().unwrap_or(0), dressed.into_values().max().unwrap_or(0)];
    // The jump elements S reaches, once per part reached from (`SplitLayout::turned`).
    lay.turned = plan.jump_elements.iter().map(|e| {
        let from: std::collections::BTreeSet<u32> = lay.folded.iter().flat_map(|(_, pk)| pk.iter()).filter(|x| x.0 as usize == place[e.a as usize]).map(|x| part[x.1 as usize]).collect();
        from.len() as u32
    }).sum();
    // One sum per target made; a target whose terms are the mirror of an earlier target's takes that sum's conjugate
    // (`SplitLayout::product_adds`): the mirror of (τ; a, c) is (−τ; c, a), of a term its S entry's and its V cell's
    // mirrors with the sign turned.
    let opposite: Vec<Option<u32>> = plan.beats.iter().map(|b| plan.beats.iter().position(|o| o.coordinates.iter().zip(&b.coordinates).all(|(x, y)| *x == -*y)).map(|s| s as u32)).collect();
    let mirror_cell = |cell: u32| -> Option<u32> {
        let (slot, r, c) = (cell as usize / n2, (cell as usize % n2) / n, cell as usize % n);
        opposite[slot].map(|o| o * n2 as u32 + (c * n + r) as u32)
    };
    let mut mirror_entry = vec![None; s_index.len()];
    for (&(fk, r, c), &e) in &s_index {
        let other = opposite[lay.folded[fk].0 as usize].and_then(|o| lay.folded.iter().position(|f| f.0 == o));
        mirror_entry[e as usize] = other.and_then(|fo| s_index.get(&(fo, c, r)).copied());
    }
    lay.mirror = mirror_entry.iter().enumerate().map(|(e, m)| m.filter(|&m| (m as usize) < e).unwrap_or(u32::MAX)).collect();
    let mut by_target: BTreeMap<u32, Vec<(u32, u32, i8)>> = BTreeMap::new();
    for &(t, si, v, sign) in &lay.product_terms {
        by_target.entry(t).or_default().push((si, v, if sign > 0.0 { 1 } else { -1 }));
    }
    for terms in by_target.values_mut() {
        terms.sort_unstable();
    }
    let mut sum_of: BTreeMap<u32, u32> = BTreeMap::new();
    let mut terms: Vec<(u32, u32, u32, f64)> = Vec::new();
    for (&t, list) in &by_target {
        let mirrored = mirror_cell(t).filter(|&m| m < t).and_then(|m| {
            let mut turned: Option<Vec<(u32, u32, i8)>> = list.iter().map(|&(si, v, sign)| Some((mirror_entry[si as usize]?, mirror_cell(v)?, -sign))).collect();
            if let Some(x) = turned.as_mut() {
                x.sort_unstable();
            }
            (turned.as_ref() == by_target.get(&m)).then(|| sum_of[&m])
        });
        match mirrored {
            Some(sum) => lay.product_adds.push((t, sum, true)),
            None => {
                let sum = sum_of.len() as u32;
                sum_of.insert(t, sum);
                lay.product_adds.push((t, sum, false));
                terms.extend(list.iter().map(|&(si, v, sign)| (sum, si, v, 0.5 * f64::from(sign))));
            }
        }
    }
    lay.product_terms = terms;
    lay.matrix = lay_matrix(&lay.folded, &part, plan, gone);
    cells.extend(lay.matrix.targets.iter().copied());
    cells.sort_unstable();
    cells.dedup();
    split.layout = lay;
    cells
}

thread_local! {
    /// The split's per-node scratch: the decay's G and N (`MatrixDecay`) and the cells `decay_runs` writes beside G
    /// (its −(i/2)Γ, not read here).
    static SCRATCH: RefCell<(Vec<C64>, Vec<C64>, Vec<C64>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}
/// One product term onto its sum: sum += sign·(∂S·V + S·(V, ∂V)), V and ∂_iV at `elements[i·sn2 + v]` -- the
/// scalar products and sums in their order, four numbers a vector where the build has AVX2. Safety: v < sn2,
/// `elements` holds 4·sn2.
#[inline(always)]
unsafe fn product_term(sum: &mut [C64; 4], sv: C64, dsv: &[C64; 3], elements: &[C64], v: usize, sn2: usize, sign: f64) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let e = elements.as_ptr() as *const f64;
        // (V, ∂_xV) and (∂_yV, ∂_zV), then their real and imaginary parts [V, ∂_y, ∂_x, ∂_z]
        let first = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(e.add(2 * v))), _mm_loadu_pd(e.add(2 * (sn2 + v))));
        let second = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(e.add(2 * (2 * sn2 + v)))), _mm_loadu_pd(e.add(2 * (3 * sn2 + v))));
        let (vr, vi) = (_mm256_unpacklo_pd(first, second), _mm256_unpackhi_pd(first, second));
        let d = dsv.as_ptr() as *const f64;
        let first = _mm256_insertf128_pd::<1>(_mm256_setzero_pd(), _mm_loadu_pd(d));
        let second = _mm256_loadu_pd(d.add(2));
        let (zr, zi) = (_mm256_unpacklo_pd(first, second), _mm256_unpackhi_pd(first, second));
        // ∂S·V first, S·∂V second, as the scalar sum takes them (the value's lane: 0·V + S·V)
        let (ar, ai) = (_mm256_set1_pd((*elements.get_unchecked(v)).re), _mm256_set1_pd((*elements.get_unchecked(v)).im));
        let qr = _mm256_sub_pd(_mm256_mul_pd(zr, ar), _mm256_mul_pd(zi, ai));
        let qi = _mm256_add_pd(_mm256_mul_pd(zr, ai), _mm256_mul_pd(zi, ar));
        let (tr, ti) = (_mm256_set1_pd(sv.re), _mm256_set1_pd(sv.im));
        let pr = _mm256_sub_pd(_mm256_mul_pd(tr, vr), _mm256_mul_pd(ti, vi));
        let pi = _mm256_add_pd(_mm256_mul_pd(tr, vi), _mm256_mul_pd(ti, vr));
        let by = _mm256_set1_pd(sign);
        let (gr, gi) = (_mm256_mul_pd(_mm256_add_pd(qr, pr), by), _mm256_mul_pd(_mm256_add_pd(qi, pi), by));
        // back to pairs (re, im): the low halves' are V and ∂_x, the high halves' ∂_y and ∂_z
        let (lo, hi) = (_mm256_unpacklo_pd(gr, gi), _mm256_unpackhi_pd(gr, gi));
        let out = sum.as_mut_ptr() as *mut f64;
        _mm256_storeu_pd(out, _mm256_add_pd(_mm256_loadu_pd(out), lo));
        _mm256_storeu_pd(out.add(4), _mm256_add_pd(_mm256_loadu_pd(out.add(4)), hi));
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let vv = elements[v];
        sum[0] += (sv * vv).scale(sign);
        for i in 0..3 {
            let g = dsv[i] * vv + sv * elements[(1 + i) * sn2 + v];
            sum[1 + i] += g.scale(sign);
        }
    }
}

thread_local! {
    /// The products' sums per node (`SplitLayout::product_adds`): value and three gradients each.
    static SUMS: RefCell<Vec<[C64; 4]>> = const { RefCell::new(Vec::new()) };
}
thread_local! {
    /// The split's diagonal per node: d_a and its three gradients ∂_id_a (4n numbers, [d | ∂_xd | ∂_yd | ∂_zd]), sized by
    /// the node and kept from node to node.
    static DIAGONAL: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Per node the S entries' largest numbers `carry_deviation` reads: |S|, |∇S| (the largest axis), |δS|, |δ∇S|,
/// |S| + |δS|, |∇S| + |δ∇S|, and of the folded V (the products' second factors) |V| and |∇V|.
#[derive(Clone, Copy, Default)]
pub(super) struct Largest {
    s: f64,
    g: f64,
    ds: f64,
    dgs: f64,
    s_ds: f64,
    g_dgs: f64,
    v: f64,
    grad_v: f64,
}

/// (tests) The largest numbers with |S|, |∇S|, |S| + |δS|, |∇S| + |δ∇S| given.
#[cfg(test)]
pub(super) fn largest_of(s: f64, g: f64, s_ds: f64, g_dgs: f64) -> Largest {
    Largest { s, g, s_ds, g_dgs, ..Largest::default() }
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

/// The node's x_T for a diffusion read on L where the channels are L(1 − S) (`SplitLayout::plain_diffusion`): the
/// element left out is L·S, at most `crowd` terms on one element, each within (|L| + δ_L)(|S| + |δS|) in value and
/// (|∇L| + δ_∇L)(|S| + |δS|) + (|L| + δ_L)(|∇S| + |δ∇S|) in gradient -- a deviation of the jump elements the
/// diffusion reads, over the sizes the node's maker reads its deviation against, the larger of the two as x_T reads
/// values and gradients (`carry_deviation`). x the node's deviation before the carry. Not a number of any size where
/// a move has nothing to be read against. Work: counted by the caller.
pub(super) fn plain_diffusion_deviation(crowd: u32, m: &Largest, most: [[f64; 2]; 2], x: [f64; 2]) -> f64 {
    let [_, [most_l, most_gl]] = most;
    let (l, gl) = (most_l * (1.0 + x[0]), most_gl * (1.0 + x[1]));
    let cd = crowd as f64;
    let of = |move_: f64, most: f64| -> f64 { if move_ > 0.0 { if most > 0.0 { move_ / most } else { f64::INFINITY } } else { 0.0 } };
    larger(of(cd * l * m.s_ds, most_l), of(cd * (gl * m.s_ds + l * m.g_dgs), most_gl))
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
/// gradients); the channels L′ = L(1 − S), ∇L′ = ∇L(1 − S) − L∇S left as L with S and ∇S kept on the node (`Node::split_s`); the
/// node's deviation carried through S (`carry_deviation`) on `most` = [[generator value, gradient], [jump value,
/// gradient]]: the sizes the node's maker read its deviation against (the table node's `most`; the point fold's own),
/// so that x·most is the absolute bound the maker guarantees; the decay Γ′ = Σ (L′_c P_b)†(L′_c P_b) made once
/// by whole matrices (`MatrixDecay`); no probes (`Node::probes`). Work: counted.
pub fn split_into_flat(split: &Split, layout: &NodeLayout, node: &mut Node, most: [[f64; 2]; 2]) -> Work {
    assert!(split.split, "split_into on a model that does not split");
    let lay = &split.layout;
    let n = layout.n;
    let n2 = n * n;
    let sn2 = layout.beats.len() * n2;
    let mut count = 0usize;
    let carry = node.deviation != [0.0; 2];
    let plain = lay.plain_diffusion;
    let deviation = (most[0][0] * node.deviation[0], most[0][1] * node.deviation[1], most[0][1]);
    let mut largest = Largest::default();
    // A split node makes no probes (`Node::probes`).
    node.probes_made = crate::node::Probing::NONE;
    let (mut s, mut ds) = (std::mem::take(&mut node.s), std::mem::take(&mut node.s_grad));
    DIAGONAL.with(|diagonal| {
        let mut diagonal = diagonal.borrow_mut();
        diagonal.clear();
        diagonal.extend((0..4).flat_map(|i| (0..n).map(move |a| (i, a))).map(|(i, a)| node.elements[i * sn2 + a * n + a].re));
        let (d, dd) = diagonal.split_at(n);
        let dd: [&[f64]; 3] = std::array::from_fn(|i| &dd[i * n..(i + 1) * n]);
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
                let mirror = lay.mirror.get(entry).copied().unwrap_or(u32::MAX);
                entry += 1;
                if mirror != u32::MAX {
                    // −conj of the entry it mirrors (the same sizes: nothing new for `largest`).
                    let (sm, gm) = (s[mirror as usize], ds[mirror as usize]);
                    s.push(-sm.conj());
                    ds.push(gm.map(|g| -g.conj()));
                    continue;
                }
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
                if carry || plain {
                    let axis = |z: [C64; 3]| z.iter().map(|w| w.norm_sqr()).fold(0.0, larger).sqrt();
                    let (sm, gm) = (sab.norm_sqr().sqrt(), axis(grad));
                    let (ds, dgs) = if carry { entry_moves(denominator.abs(), sm, gm, deviation) } else { (0.0, 0.0) };
                    let m = &mut largest;
                    (m.s, m.g, m.ds, m.dgs) = (larger(m.s, sm), larger(m.g, gm), larger(m.ds, ds), larger(m.dgs, dgs));
                    (m.s_ds, m.g_dgs) = (larger(m.s_ds, sm + ds), larger(m.g_dgs, gm + dgs));
                }
                if carry {
                    let m = &mut largest;
                    // the squares' largest; their roots after the entries (the root of the largest is the largest root)
                    m.v = larger(m.v, node.elements[cell].norm_sqr());
                    m.grad_v = larger(m.grad_v, [node.elements[sn2 + cell], node.elements[2 * sn2 + cell], node.elements[3 * sn2 + cell]].iter().map(|w| w.norm_sqr()).fold(0.0, larger));
                }
            }
        }
        count += s.len() * 16;
        // The diffusion's undressed channels (`SplitLayout::plain_diffusion`), on the deviation the maker gave.
        let left_out = if plain { plain_diffusion_deviation(lay.crowd[1], &largest, most, node.deviation) } else { 0.0 };
        if carry {
            (largest.v, largest.grad_v) = (largest.v.sqrt(), largest.grad_v.sqrt());
            node.deviation = carry_deviation(lay.crowd, &largest, most, node.deviation);
            count += 12 * s.len();
        }
        if plain {
            node.deviation[1] += left_out;
            count += 4 * s.len() + 12;
        }
        // The products' sums (value and three gradients each), then onto their targets, a mirrored target its
        // conjugate (`SplitLayout::product_adds`).
        SUMS.with(|sums| {
            let mut sums = sums.borrow_mut();
            sums.clear();
            sums.resize(lay.product_adds.iter().filter(|a| !a.2).count(), [C64::ZERO; 4]);
            assert!(lay.product_terms.iter().all(|t| (t.0 as usize) < sums.len() && (t.1 as usize) < s.len() && (t.2 as usize) < sn2) && node.elements.len() >= 4 * sn2 && ds.len() == s.len());
            for &(t, si, v, sign) in &lay.product_terms {
                let (si, v) = (si as usize, v as usize);
                // SAFETY: every index within its array (asserted above for every term).
                unsafe { product_term(sums.get_unchecked_mut(t as usize), *s.get_unchecked(si), ds.get_unchecked(si), &node.elements, v, sn2, sign) };
            }
            for &(cell, sum, turned) in &lay.product_adds {
                for (i, &x) in sums[sum as usize].iter().enumerate() {
                    node.elements[i * sn2 + cell as usize] += if turned { x.conj() } else { x };
                }
            }
        });
        count += lay.product_terms.len() * 8;
        for &c in &lay.between {
            for i in 0..4 {
                node.elements[i * sn2 + c as usize] = C64::ZERO;
            }
        }
    });
    // The decay by whole matrices (`MatrixDecay`): G of the undressed elements, N = G·A, Γ′ = A†·N on the parts.
    let m = &lay.matrix;
    SCRATCH.with(|area| {
        let (g, nn, beside) = &mut *area.borrow_mut();
        for v in [&mut *g, &mut *beside] {
            v.clear();
            v.resize(m.g_len, C64::ZERO);
        }
        nn.clear();
        nn.resize(m.n_len, C64::ZERO);
        if !m.g_pairs.is_empty() {
            // SAFETY: the pairs are jump elements of this model's plan, the runs' cells below g_len (`lay_matrix`).
            unsafe { crate::node::flat::decay_runs(&m.g_runs, &m.g_pairs, &node.jump, g, beside) };
        }
        for &(to, from) in &m.g_mirrors {
            g[to as usize] = g[from as usize].conj();
        }
        for &(c, gc) in &m.n_copies {
            nn[c as usize] += g[gc as usize];
        }
        // The terms of one cell lie one after another: summed aside and written once (the same sums in their order).
        let mut i = 0;
        while i < m.n_terms.len() {
            let c = m.n_terms[i].0;
            let mut sum = nn[c as usize];
            while i < m.n_terms.len() && m.n_terms[i].0 == c {
                sum -= g[m.n_terms[i].1 as usize] * s[m.n_terms[i].2 as usize];
                i += 1;
            }
            nn[c as usize] = sum;
        }
        for &(c, nc) in &m.f_copies {
            node.decay[c as usize] += nn[nc as usize];
        }
        let mut i = 0;
        while i < m.f_terms.len() {
            let c = m.f_terms[i].0;
            let mut sum = node.decay[c as usize];
            while i < m.f_terms.len() && m.f_terms[i].0 == c {
                sum -= s[m.f_terms[i].1 as usize].conj() * nn[m.f_terms[i].2 as usize];
                i += 1;
            }
            node.decay[c as usize] = sum;
        }
        for &(to, from) in &m.mirrors {
            node.decay[to as usize] = node.decay[from as usize].conj();
        }
        let half_i = C64::new(0.0, 0.5);
        for &c in &m.targets {
            node.elements[c as usize] -= half_i * node.decay[c as usize];
        }
    });
    (node.s, node.s_grad) = (s, ds);
    let w = Work(COMPLEX * (count + m.g_pairs.len() + m.n_terms.len() + m.f_terms.len() + m.targets.len()) as f64 + DIVISION * lay.waves.len() as f64 + MOVED * (4 * lay.between.len() + 4 * lay.product_adds.len() + m.n_copies.len() + m.f_copies.len() + m.mirrors.len() + m.g_mirrors.len()) as f64);
    node.work += w;
    w
}
