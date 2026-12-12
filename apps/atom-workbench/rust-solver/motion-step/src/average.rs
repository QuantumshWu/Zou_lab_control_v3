//! The ensemble average of the step at a node the atom is held at (spec `14_step.md` §12; `18_solve.md` §8): the
//! motion's special case in which r, κ and the node never change.
//!
//! **What it is.** A trajectory's step propagates x under the node's Ĝ(t) = Σ_k Ĝ_k·e^{−iΩ_k t} and jumps by the
//! node's channels L_c(t) = Σ_k L_c⁽ᵏ⁾·e^{−iΩ_k t} at random times. Averaged over every jump history, ρ = E[x x†]
//! obeys dρ/dt = −i(Ĝρ − ρĜ†) + Σ_c L_c ρ L_c† (Ĝ holds −(i/2)ΣL†L). Where the atom does not move the node is one for
//! the whole run, so the average is taken once, exactly, instead of sampled: no trajectory, no random number, no
//! statistical error. The node, its slots and its channels are the step's own, and the rest generator is decomposed
//! by the kernel's block eigen-decomposition (`motion_core::eig_blocks`).
//!
//! **The frame of the average.** A state's amplitude may be turned, ψ_s = e^{−if_s t}ψ′_s: the element b ← a of the
//! slot Ω_k then oscillates at Ω_k − f_b + f_a and the rest diagonal loses f_s; the populations are the same. The
//! turns are chosen so that the largest elements stand still: the elements between two states, of every slot,
//! largest first, each put at rest where its two states are not yet tied (a largest spanning forest; a node of the
//! rest slot alone keeps f = 0). What cannot be put at rest stays between the harmonics. It is a choice of how the
//! same equation is split into its own part and the rest, made for the solve's cost only.
//!
//! **The harmonics.** ρ(t) = Σ_v ρ_v(t)·e^{−iω_v t}, one ρ_v per frequency: v the integer vectors the displacements
//! generate (a node whose elements all stand still has v = 0 alone), taken modulo the combinations whose frequency is
//! exactly zero -- the quotient of the integer lattice by them. Two vectors apart by such a combination turn alike for
//! all time, so they are one Fourier component of ρ(t): kept apart they would be the problem at every relative phase
//! of the beams at once, where the scene has one. The combinations are read from the request's numbers exactly, never
//! by comparing frequencies: two frequency axes with the same value bit for bit (`Model::same_frequency_axes`) make
//! e_i − e_j, and a vector is written with each such group's sum on its first axis. Every element keeps its complex
//! value, which holds the beam's phase at the focus, so the elements that meet on one harmonic add at the scene's
//! phases. The field X = (ρ_v) obeys a constant equation dX/dt = A·X:
//!   (A X)_v = iω_v ρ_v − i(Ĝ₀ρ_v − ρ_vĜ₀†) + Σ_{d ≠ 0} [−iĜ_d ρ_{v − d} + iρ_{v + d}Ĝ_d†]
//!             + Σ_c Σ_{e, e′} L_c⁽ᵉ⁾ ρ_{v − d_e + d_e′} L_c⁽ᵉ′⁾†,
//! Ĝ_d the elements of displacement d in that frame, e the elements of a channel's components, each on its own
//! displacement; X(0) = ρ(0) on v = 0. The populations are p_s(t) = Re Σ_v (ρ_v)_ss·e^{−iω_v t}. No harmonic is cut
//! by a rule: a field holds the blocks that are not zero, a harmonic is registered when an element first reaches
//! it, and a block below a solve's tolerance of its field is left out of a basis vector (a choice of the subspace,
//! below).
//!
//! **The subspace and the reduced equation.** X(t) is taken in a subspace with the orthonormal basis Q: the reduced
//! equation dy/dt = H·y, H = Q†AQ, y(0) = Q†X(0), with A applied to every basis vector exactly (the node's elements
//! as they lie, in the model basis). Whatever the subspace, this is the Galerkin projection of the exact equation;
//! the subspace decides only how fast it converges. Its vectors: X(0), then the resolvents (σ − A)⁻¹ of the last
//! vector at the real shifts σ = 1/t, t on the decades from the shortest asked time to the longest, in turn (a
//! rational Krylov space: each shift resolves the evolution at its own time scale). Where the outputs are read the
//! trace's carrier (the identity on v = 0) joins the basis: A maps into the traceless fields, so H's carrier row is
//! zero and the trace is conserved exactly.
//!
//! **The resolvent on the kernel's decomposition.** With Ĝ₀ = VΛW (W = V⁻¹) and ρ̃ = WρW†, the part of A without
//! jumps is diagonal on each harmonic: (σ − A_free)_ab = σ − iω_v + i(λ_a − λ̄_b), its real part σ + (γ_a + γ_b)/2
//! > 0. The jumps of one harmonic land on the rows R the channels land on (r of them): J = E·U, U the map of ρ̃ to
//! the r × r landed block, E its embedding, so by the Woodbury identity (σ − A_free − J)⁻¹b = K b + K E M⁻¹ U K b,
//! M = 1 − U K E an r² × r² matrix (K the diagonal inverse), factored once per shift and harmonic. The elements
//! between harmonics are solved by GMRES preconditioned with that resolvent; a node whose elements all stand still
//! needs none. A vector is solved to `KERNEL_TOLERANCE` of what it adds to the space (of the share the last vector
//! added: a solve's error beyond that is all the next vector would be made of).
//!
//! **The outputs.** H = SΘS⁻¹ (`motion_core::eig_no_kappa`): y(t) = S·e^{Θt}·S⁻¹y(0). A Ritz value with a positive
//! real part is an artefact of the projection (the average is a contraction): it is reflected, Re θ → −Re θ, so
//! that it cannot grow to a long time. The long-time mean p̄(T) is the state at T with each element's turning in
//! the laboratory averaged over the run [0, T]: the element (s, s′) of the harmonic v turns at Ω = ω_v + f_s − f_s′
//! (f the states' frame rates with the average's turns), and its weight is (1/T)∫₀ᵀ e^{−iΩt} dt =
//! e^{−iΩT/2}·sinc(ΩT/2). An element that turns slowly against 1/T is read as it stands at T -- where beats are
//! commensurate and a combination does not turn, its harmonics add at the scene's phases, as the trajectory sums
//! them --, one that turns fast is averaged away, O(1/(ΩT)); between, the mean goes over continuously, with no
//! judgement of which frequency is zero.
//!
//! **The error** of an output is its change between two consecutive readings (the readings' sizes grow by 2^{1/3},
//! each costing a decomposition of H): measured, per output. The run stops where every output's change is within
//! `KERNEL_TOLERANCE`; where no shift adds a vector (the space is invariant: the reduced equation is exact); or
//! where the change is no smaller than it was at half the space (more vectors do not lower it: the outputs stand
//! with that change as their error). Beside it the reduced decomposition's rounding, per mode u times its condition
//! ‖s_k‖‖l_k‖ times what the populations hold of it. Both are booked by the caller.

use motion_core::units::{KERNEL_TOLERANCE, UNIT_ROUNDOFF};
use motion_core::{eig_blocks, eig_no_kappa, gmres, larger, Lu, Mat, Stop, Vector, Work, C64};
use motion_model::Node;
use rayon::prelude::*;
use std::collections::HashMap;

/// A field: per registered harmonic its n × n block (row-major, the model basis), empty where zero; harmonics past
/// its length are zero.
type Field = Vec<Vec<C64>>;

/// The blocks below `share` of the field's norm made zero, the trailing zero blocks let go.
fn trim(x: &mut Field, share: f64) {
    let total: f64 = x.iter().flatten().map(|z| z.norm_sqr()).sum();
    let floor = share * share * total;
    for b in x.iter_mut() {
        if !b.is_empty() && b.iter().map(|z| z.norm_sqr()).sum::<f64>() <= floor {
            b.clear();
        }
    }
    while x.last().is_some_and(|b| b.is_empty()) {
        x.pop();
    }
}

/// The run's average of a turning e^{−iΩt} read at T (module documentation, "the outputs"): (1/T)∫₀ᵀ e^{−iΩt} dt =
/// e^{−iΩT/2}·sinc(ΩT/2); 1 where it does not turn.
fn window(omega: f64, t: f64) -> C64 {
    let x = 0.5 * omega * t;
    let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
    C64::cis(-x).scale(sinc)
}

/// An n × n matrix by its nonzero elements, row by row.
struct Rows {
    n: usize,
    rows: Vec<Vec<(usize, C64)>>,
}

impl Rows {
    fn of(n: usize, data: &[C64]) -> Rows {
        Rows { n, rows: (0..n).map(|i| (0..n).filter(|&j| data[i * n + j] != C64::ZERO).map(|j| (j, data[i * n + j])).collect()).collect() }
    }
    fn is_zero(&self) -> bool {
        self.rows.iter().all(|r| r.is_empty())
    }
    /// out += α·(G·X).
    fn left(&self, alpha: C64, x: &[C64], out: &mut [C64]) {
        let n = self.n;
        for (i, row) in self.rows.iter().enumerate() {
            for &(k, g) in row {
                let a = alpha * g;
                for j in 0..n {
                    out[i * n + j] = out[i * n + j].mul_add(a, x[k * n + j]);
                }
            }
        }
    }
    /// out += α·(X·G†).
    fn right_adjoint(&self, alpha: C64, x: &[C64], out: &mut [C64]) {
        let n = self.n;
        for (j, row) in self.rows.iter().enumerate() {
            for &(k, g) in row {
                let a = alpha * g.conj();
                for i in 0..n {
                    out[i * n + j] = out[i * n + j].mul_add(a, x[i * n + k]);
                }
            }
        }
    }
}

/// The harmonics registered so far and the displacements the node's elements make between them.
struct Lattice {
    index: HashMap<Vec<i32>, usize>,
    coordinates: Vec<Vec<i32>>,
    /// ω_v (rad/µs): exactly 0 for v = 0.
    omega: Vec<f64>,
    /// The displacements (vector, frequency); the first is zero.
    moves: Vec<(Vec<i32>, f64)>,
    /// Per harmonic and displacement the harmonic it reaches, once asked.
    next: Vec<Vec<Option<usize>>>,
    /// Per axis the first axis of the same frequency (`Model::same_frequency_axes`).
    same: Vec<usize>,
}

impl Lattice {
    fn new(same: &[usize]) -> Lattice {
        let zero = vec![0; same.len()];
        Lattice { index: HashMap::from([(zero.clone(), 0)]), coordinates: vec![zero.clone()], omega: vec![0.0], moves: vec![(zero, 0.0)], next: vec![vec![Some(0)]], same: same.to_vec() }
    }
    /// The displacement's index, registered where new; the vector taken modulo the zero-frequency combinations (each
    /// group of axes of one frequency summed on its first axis: a linear map, so every harmonic reached from v = 0 by
    /// such moves is written the same way).
    fn a_move(&mut self, raw: Vec<i32>, frequency: f64) -> usize {
        let mut vector = vec![0; raw.len()];
        for (i, c) in raw.into_iter().enumerate() {
            vector[self.same[i]] += c;
        }
        match self.moves.iter().position(|m| m.0 == vector) {
            Some(d) => d,
            None => {
                self.moves.push((vector, frequency));
                self.moves.len() - 1
            }
        }
    }
    /// The harmonic `d` reaches from `h`, registered where new (its frequency the sum along the way it was first
    /// reached by).
    fn reach(&mut self, h: usize, d: usize) -> usize {
        if self.next[h].len() < self.moves.len() {
            self.next[h].resize(self.moves.len(), None);
        }
        if let Some(t) = self.next[h][d] {
            return t;
        }
        let vector: Vec<i32> = self.coordinates[h].iter().zip(&self.moves[d].0).map(|(a, b)| a + b).collect();
        let t = match self.index.get(&vector) {
            Some(&t) => t,
            None => {
                let t = self.coordinates.len();
                self.index.insert(vector.clone(), t);
                self.coordinates.push(vector);
                self.omega.push(self.omega[h] + self.moves[d].1);
                self.next.push(Vec::new());
                t
            }
        };
        self.next[h][d] = Some(t);
        t
    }
}

/// One long-time mean (module documentation).
#[derive(Clone, Debug)]
pub struct Mean {
    /// T (µs).
    pub time: f64,
    /// p̄_s(T).
    pub populations: Vec<f64>,
    /// The state at T without the laboratory frame's oscillations (n × n).
    pub density: Mat,
    /// The populations' largest change between the last two passes.
    pub change: f64,
    /// The reduced decomposition's rounding at T.
    pub rounding: f64,
}

/// The average's outputs (module documentation).
#[derive(Clone, Debug)]
pub struct Averaged {
    /// Per output time the populations p_s(t).
    pub rows: Vec<Vec<f64>>,
    /// Per output time the populations' largest change between the last two passes (zero where the space is
    /// invariant).
    pub changes: Vec<f64>,
    /// Per output time the reduced decomposition's rounding.
    pub roundings: Vec<f64>,
    pub means: Vec<Mean>,
    /// The slowest decay (1/µs) among the Ritz modes the populations hold above `KERNEL_TOLERANCE`; none where
    /// none decays.
    pub slowest: Option<f64>,
    /// The basis' vectors, the harmonics registered, the passes over the shifts, the inner iterations in all (run
    /// record).
    pub columns: usize,
    pub harmonics: usize,
    pub passes: usize,
    pub inner: usize,
    /// Whether the space became invariant (the reduced equation exact).
    pub invariant: bool,
}

/// The node's average (module documentation).
pub struct Average {
    n: usize,
    rest: Rows,
    /// Per slot k ≥ 1 with an element: the displacements +c_k and −c_k, Ĝ_k.
    slots: Vec<(usize, usize, Rows)>,
    /// Per displacement the jumps' elements (target element, source element, Σ L·L̄).
    jumps: Vec<(usize, Vec<(u32, u32, C64)>)>,
    /// R, the rows the channels land on.
    landed: Vec<usize>,
    lambda: Vec<C64>,
    v: Mat,
    w: Mat,
    v_adjoint: Mat,
    w_adjoint: Mat,
    /// U in the eigenbasis: r² × n², the jumps of one harmonic.
    u: Vec<C64>,
    lattice: Lattice,
    /// Per (shift, harmonic) the factored M.
    factors: HashMap<(usize, usize), Lu>,
    /// The states' frame rates f_s with the average's turns (rad/µs).
    rates: Vec<f64>,
    inner: usize,
}

/// One term of A between two harmonics: the rest's own action, a slot's left or right action, a displacement's
/// jumps (indices into `Average::slots` and `Average::jumps`).
#[derive(Clone, Copy)]
enum Term {
    Rest,
    Left(usize),
    Right(usize),
    Jump(usize),
}

/// A · B for n × n row-major slices.
fn product(n: usize, a: &[C64], b: &[C64], out: &mut [C64]) {
    out.fill(C64::ZERO);
    for i in 0..n {
        for k in 0..n {
            let x = a[i * n + k];
            if x == C64::ZERO {
                continue;
            }
            for j in 0..n {
                out[i * n + j] = out[i * n + j].mul_add(x, b[k * n + j]);
            }
        }
    }
}

impl Average {
    /// The average of `node` (module documentation); `rates`: the states' frame rates (`Model::state_lab_rates`);
    /// `same`: per frequency axis the first axis of the same frequency (`Model::same_frequency_axes`), one entry per
    /// axis of the node's beats. Err where the rest generator's decomposition fails.
    pub fn of(node: &Node, mut rates: Vec<f64>, same: &[usize]) -> Result<Average, String> {
        let n = node.dimension();
        let nn = n * n;
        let beats = node.beats();
        let axes = beats[0].coordinates.len();
        // The states' turns (module documentation, "the frame of the average"): the elements between two states,
        // largest first, each put at rest where its two states are not yet tied.
        let mut edges: Vec<(f64, usize, usize, usize)> = Vec::new();
        for k in 0..beats.len() {
            let g = node.generator(k);
            for b in 0..n {
                for a in 0..n {
                    if a != b && g[b * n + a] != C64::ZERO {
                        edges.push((g[b * n + a].abs(), k, b, a));
                    }
                }
            }
        }
        edges.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)).then(x.3.cmp(&y.3)));
        let mut tied: Vec<usize> = (0..n).collect();
        let mut turns: Vec<(Vec<i32>, f64)> = vec![(vec![0; axes], 0.0); n];
        for &(_, k, b, a) in &edges {
            if tied[b] == tied[a] {
                continue;
            }
            // c_b − c_a = the element's beat: b's group turns by what is missing.
            let shift: Vec<i32> = (0..axes).map(|i| beats[k].coordinates[i] + turns[a].0[i] - turns[b].0[i]).collect();
            let rate = beats[k].value + turns[a].1 - turns[b].1;
            let (from, to) = (tied[b], tied[a]);
            for s in 0..n {
                if tied[s] == from {
                    turns[s].0.iter_mut().zip(&shift).for_each(|(c, d)| *c += d);
                    turns[s].1 += rate;
                    tied[s] = to;
                }
            }
        }
        for (f, turn) in rates.iter_mut().zip(&turns) {
            *f += turn.1;
        }
        // The generator's elements by the displacement they make in that frame; the rest's diagonal less the turns.
        let mut lattice = Lattice::new(same);
        let mut parts: Vec<Vec<C64>> = vec![vec![C64::ZERO; nn]];
        for (k, beat) in beats.iter().enumerate() {
            let g = node.generator(k);
            for b in 0..n {
                for a in 0..n {
                    let x = g[b * n + a];
                    if x == C64::ZERO {
                        continue;
                    }
                    let vector: Vec<i32> = (0..axes).map(|i| beat.coordinates[i] - turns[b].0[i] + turns[a].0[i]).collect();
                    let d = lattice.a_move(vector, beat.value - turns[b].1 + turns[a].1);
                    if parts.len() <= d {
                        parts.resize(d + 1, vec![C64::ZERO; nn]);
                    }
                    parts[d][b * n + a] += x;
                }
            }
        }
        for s in 0..n {
            parts[0][s * n + s] = parts[0][s * n + s] - C64::real(turns[s].1);
        }
        let rest = Rows::of(n, &parts[0]);
        let mut slots = Vec::new();
        for (d, part) in parts.iter().enumerate().skip(1) {
            let g = Rows::of(n, part);
            if g.is_zero() {
                continue;
            }
            let (vector, rate) = lattice.moves[d].clone();
            let minus = lattice.a_move(vector.iter().map(|c| -c).collect(), -rate);
            slots.push((d, minus, g));
        }
        // The jumps: per channel (class, emission axis) every pair of its components' elements, each element on its
        // own beat in that frame.
        let mut sums: Vec<HashMap<(u32, u32), C64>> = vec![HashMap::new()];
        let mut landed = vec![false; n];
        let mut own: Vec<(Vec<i32>, f64)> = Vec::new();
        let mut between: HashMap<(usize, usize), usize> = HashMap::new();
        for (ci, class) in node.classes().iter().enumerate() {
            // Per component and element: its own beat's index in `own`.
            let mut places: Vec<Vec<usize>> = Vec::with_capacity(class.components.len());
            for a in &class.components {
                let beat = &beats[a.slot as usize];
                places.push(
                    a.entries
                        .iter()
                        .map(|&(row, col)| {
                            let (r, c) = (&turns[row as usize], &turns[col as usize]);
                            let vector: Vec<i32> = (0..axes).map(|i| beat.coordinates[i] - r.0[i] + c.0[i]).collect();
                            match own.iter().position(|o| o.0 == vector) {
                                Some(at) => at,
                                None => {
                                    own.push((vector, beat.value - r.1 + c.1));
                                    own.len() - 1
                                }
                            }
                        })
                        .collect(),
                );
            }
            for (ka, a) in class.components.iter().enumerate() {
                let (_, la, _) = node.component(ci, ka);
                for (kb, b) in class.components.iter().enumerate() {
                    if a.axis != b.axis {
                        continue;
                    }
                    let (_, lb, _) = node.component(ci, kb);
                    for ((&(row_a, col_a), &x), &pa) in a.entries.iter().zip(la).zip(&places[ka]) {
                        if x == C64::ZERO {
                            continue;
                        }
                        landed[row_a as usize] = true;
                        for ((&(row_b, col_b), &y), &pb) in b.entries.iter().zip(lb).zip(&places[kb]) {
                            if y == C64::ZERO {
                                continue;
                            }
                            let d = match between.get(&(pa, pb)) {
                                Some(&d) => d,
                                None => {
                                    let vector: Vec<i32> = own[pa].0.iter().zip(&own[pb].0).map(|(p, q)| p - q).collect();
                                    let d = lattice.a_move(vector, own[pa].1 - own[pb].1);
                                    between.insert((pa, pb), d);
                                    d
                                }
                            };
                            if sums.len() <= d {
                                sums.resize(d + 1, HashMap::new());
                            }
                            let key = ((row_a as usize * n + row_b as usize) as u32, (col_a as usize * n + col_b as usize) as u32);
                            let at = sums[d].entry(key).or_insert(C64::ZERO);
                            *at = at.mul_add(x, y.conj());
                        }
                    }
                }
            }
        }
        let mut jumps: Vec<(usize, Vec<(u32, u32, C64)>)> = Vec::new();
        for (d, sum) in sums.into_iter().enumerate() {
            let mut list: Vec<(u32, u32, C64)> = sum.into_iter().filter(|(_, z)| *z != C64::ZERO).map(|((o, i), z)| (o, i, z)).collect();
            list.sort_unstable_by_key(|e| (e.0, e.1));
            if !list.is_empty() {
                jumps.push((d, list));
            }
        }
        let landed: Vec<usize> = (0..n).filter(|&s| landed[s]).collect();
        let r = landed.len();
        // The kernel's decomposition of the rest generator, block by block: the blocks are the states its elements
        // tie.
        let mut block_of: Vec<usize> = (0..n).collect();
        for b in 0..n {
            for a in 0..n {
                if parts[0][b * n + a] != C64::ZERO && block_of[a] != block_of[b] {
                    let (from, to) = (block_of[a].max(block_of[b]), block_of[a].min(block_of[b]));
                    block_of.iter_mut().filter(|x| **x == from).for_each(|x| *x = to);
                }
            }
        }
        let blocks: Vec<Vec<usize>> = (0..n).filter(|&s| block_of[s] == s).map(|s| (0..n).filter(|&x| block_of[x] == s).collect()).collect();
        let g0 = Mat { rows: n, cols: n, data: parts[0].clone() };
        let (decomposed, _) = eig_blocks(&g0, &blocks).map_err(|e| format!("静止生成元的分块本征分解失败（{} 维，{} 次迭代）", e.dimension, e.iterations))?;
        let mut lambda = vec![C64::ZERO; n];
        let (mut v, mut w) = (Mat::zeros(n, n), Mat::zeros(n, n));
        for (block, e) in decomposed.blocks.iter().zip(&decomposed.eigs) {
            let m = block.len();
            for (kk, &i) in block.iter().enumerate() {
                lambda[i] = e.values[kk] + C64::real(e.centre);
                for (l, &j) in block.iter().enumerate() {
                    v.data[j * n + i] = e.right.data[l * m + kk];
                    w.data[i * n + j] = e.left.data[kk * m + l];
                }
            }
        }
        // U in the eigenbasis: the landed element (p, q) of Σ L ρ L† from ρ = V ρ̃ V†, row (p, q) = Vᵀ·U_pq·V̄.
        let mut u = vec![C64::ZERO; r * r * nn];
        if let Some((_, own)) = jumps.iter().find(|(d, _)| *d == 0) {
            let place: Vec<Option<usize>> = (0..n).map(|s| landed.iter().position(|&x| x == s)).collect();
            let mut plain = vec![C64::ZERO; r * r * nn];
            for &(o, i, z) in own {
                let (p, q) = (place[o as usize / n].expect("a landed row"), place[o as usize % n].expect("a landed row"));
                plain[(p * r + q) * nn + i as usize] = z;
            }
            let v_transpose: Vec<C64> = (0..nn).map(|k| v.data[(k % n) * n + k / n]).collect();
            let v_conj: Vec<C64> = v.data.iter().map(|z| z.conj()).collect();
            let mut half = vec![C64::ZERO; nn];
            for j in 0..r * r {
                product(n, &v_transpose, &plain[j * nn..(j + 1) * nn], &mut half);
                product(n, &half, &v_conj, &mut u[j * nn..(j + 1) * nn]);
            }
        }
        Ok(Average { n, rest, slots, jumps, landed, lambda, v_adjoint: v.adjoint(), w_adjoint: w.adjoint(), v, w, u, lattice, factors: HashMap::new(), rates, inner: 0 })
    }

    /// A·x (module documentation), every element as it lies; the harmonics reached are made one by one, each from
    /// the harmonics that reach it.
    fn apply(&mut self, x: &Field) -> Field {
        let n = self.n;
        let nn = n * n;
        // Per harmonic reached: (the harmonic it comes from, the term).
        let mut reached: Vec<Vec<(usize, Term)>> = vec![Vec::new(); x.len()];
        let mut reach = |lattice: &mut Lattice, h: usize, d: usize, term: Term| {
            let t = lattice.reach(h, d);
            if reached.len() <= t {
                reached.resize(t + 1, Vec::new());
            }
            reached[t].push((h, term));
        };
        for (h, xb) in x.iter().enumerate() {
            if xb.is_empty() {
                continue;
            }
            reach(&mut self.lattice, h, 0, Term::Rest);
            for (k, (plus, minus, _)) in self.slots.iter().enumerate() {
                reach(&mut self.lattice, h, *plus, Term::Left(k));
                reach(&mut self.lattice, h, *minus, Term::Right(k));
            }
            for (k, (d, _)) in self.jumps.iter().enumerate() {
                reach(&mut self.lattice, h, *d, Term::Jump(k));
            }
        }
        let this = &*self;
        reached
            .par_iter()
            .map(|terms| {
                if terms.is_empty() {
                    return Vec::new();
                }
                let mut out = vec![C64::ZERO; nn];
                for &(h, term) in terms {
                    let xb = &x[h];
                    match term {
                        Term::Rest => {
                            let turn = C64::new(0.0, this.lattice.omega[h]);
                            for (o, i) in out.iter_mut().zip(xb) {
                                *o = o.mul_add(turn, *i);
                            }
                            this.rest.left(-C64::I, xb, &mut out);
                            this.rest.right_adjoint(C64::I, xb, &mut out);
                        }
                        Term::Left(k) => this.slots[k].2.left(-C64::I, xb, &mut out),
                        Term::Right(k) => this.slots[k].2.right_adjoint(C64::I, xb, &mut out),
                        Term::Jump(k) => {
                            for &(o, i, z) in &this.jumps[k].1 {
                                out[o as usize] = out[o as usize].mul_add(z, xb[i as usize]);
                            }
                        }
                    }
                }
                out
            })
            .collect()
    }

    /// 1/(σ − iω_h + i(λ_a − λ̄_b)) per (a, b).
    fn inverse_diagonal(&self, sigma: f64, h: usize) -> Vec<C64> {
        let n = self.n;
        let shift = C64::new(sigma, -self.lattice.omega[h]);
        let mut k = Vec::with_capacity(n * n);
        for a in 0..n {
            for b in 0..n {
                k.push(C64::ONE / (shift + C64::I * (self.lambda[a] - self.lambda[b].conj())));
            }
        }
        k
    }

    /// The factored M = 1 − U·K·E of one harmonic at one shift (module documentation): E the landed block's
    /// embedding in the eigenbasis, E[ab][(p, q)] = W[a, R_p]·W̄[b, R_q].
    fn factor(&self, sigma: f64, h: usize) -> Result<Lu, String> {
        let n = self.n;
        let nn = n * n;
        let r = self.landed.len();
        let k = self.inverse_diagonal(sigma, h);
        let mut m = Mat::identity(r * r);
        let mut column = vec![C64::ZERO; nn];
        for p in 0..r {
            for q in 0..r {
                for a in 0..n {
                    let wa = self.w.data[a * n + self.landed[p]];
                    for bq in 0..n {
                        column[a * n + bq] = k[a * n + bq] * wa * self.w.data[bq * n + self.landed[q]].conj();
                    }
                }
                let j = p * r + q;
                for i in 0..r * r {
                    let row = &self.u[i * nn..(i + 1) * nn];
                    let s = row.iter().zip(&column).fold(C64::ZERO, |s, (a, b)| s.mul_add(*a, *b));
                    m.data[i * r * r + j] = m.data[i * r * r + j] - s;
                }
            }
        }
        Lu::factor(&m).map(|(lu, _)| lu).map_err(|e| format!("预解的小矩阵奇异（第 {} 列）", e.column))
    }

    /// (σ − A_hh)⁻¹ on one harmonic's block; `lu` its factored M (none where no channel lands).
    fn own_block(&self, sigma: f64, h: usize, lu: Option<&Lu>, bb: &[C64]) -> Vec<C64> {
        let n = self.n;
        let nn = n * n;
        let r = self.landed.len();
        let k = self.inverse_diagonal(sigma, h);
        let (mut t1, mut t2) = (vec![C64::ZERO; nn], vec![C64::ZERO; nn]);
        // b̃ = W b W†, z̃ = K b̃.
        product(n, &self.w.data, bb, &mut t1);
        product(n, &t1, &self.w_adjoint.data, &mut t2);
        for (z, kk) in t2.iter_mut().zip(&k) {
            *z = *z * *kk;
        }
        if let Some(lu) = lu {
            let mut landed = Mat::zeros(r * r, 1);
            for i in 0..r * r {
                let row = &self.u[i * nn..(i + 1) * nn];
                landed.data[i] = row.iter().zip(&t2).fold(C64::ZERO, |s, (a, b)| s.mul_add(*a, *b));
            }
            let (y, _) = lu.solve(&landed);
            for a in 0..n {
                for bq in 0..n {
                    let mut s = C64::ZERO;
                    for p in 0..r {
                        let wa = self.w.data[a * n + self.landed[p]];
                        if wa == C64::ZERO {
                            continue;
                        }
                        let mut inner = C64::ZERO;
                        for q in 0..r {
                            inner = inner.mul_add(y.data[p * r + q], self.w.data[bq * n + self.landed[q]].conj());
                        }
                        s = s.mul_add(wa, inner);
                    }
                    t2[a * n + bq] = t2[a * n + bq].mul_add(k[a * n + bq], s);
                }
            }
        }
        // x = V z̃ V†.
        product(n, &self.v.data, &t2, &mut t1);
        let mut out = vec![C64::ZERO; nn];
        product(n, &t1, &self.v_adjoint.data, &mut out);
        out
    }

    /// The resolvent of one harmonic's own part, (σ − A_hh)⁻¹ on every block of b (module documentation); `pole`
    /// names the shift for the factors' store.
    fn own_resolvent(&mut self, pole: usize, sigma: f64, b: &Field) -> Result<Field, String> {
        if !self.landed.is_empty() {
            let missing: Vec<usize> = (0..b.len()).filter(|&h| !b[h].is_empty() && !self.factors.contains_key(&(pole, h))).collect();
            // Each factor made is work done (`motion_core::alive`): a long average sends no message of its own.
            let made: Vec<Result<Lu, String>> = missing.par_iter().map(|&h| { let lu = self.factor(sigma, h); motion_core::alive::worked(); lu }).collect();
            for (h, lu) in missing.into_iter().zip(made) {
                self.factors.insert((pole, h), lu?);
            }
        }
        let this = &*self;
        Ok(b.par_iter().enumerate().map(|(h, bb)| if bb.is_empty() { Vec::new() } else { this.own_block(sigma, h, this.factors.get(&(pole, h)), bb) }).collect())
    }

    /// (σ − A)⁻¹b to `tolerance` of ‖b‖ (module documentation): GMRES on (σ − A)·P, P the harmonics' own
    /// resolvent; it stops there, or where it stalls (the solve is then as good as its vectors make it: the result is
    /// one vector of a subspace, whose quality the outputs' change measures).
    fn resolvent(&mut self, pole: usize, sigma: f64, b: &Field, tolerance: f64) -> Result<Field, String> {
        if !self.slots.is_empty() || self.jumps.iter().any(|(d, _)| *d != 0) {
            // Stalled: no lower than it was as many iterations ago as the node has displacements (each iteration
            // carries the vector one displacement further: by then every element has acted).
            let stop = Stop { tolerance, dimension: usize::MAX, stall: self.lattice.moves.len() };
            let mut step = |v: &Field| {
                let z = self.own_resolvent(pole, sigma, v)?;
                self.inner += 1;
                // An iteration is work done (`motion_core::alive`): the held average sends no checkpoint, and its
                // GMRES can run past the app's wait between the stages it does send.
                motion_core::alive::worked();
                let mut w = self.apply(&z);
                w.scale(-1.0);
                w.axpy(C64::real(sigma), &z);
                // A block below `KERNEL_TOLERANCE` of the solve's tolerance of the vector: its part in the residual
                // is below the solve's own rounding, and carrying it would take every harmonic the weakest element
                // reaches through the solve.
                trim(&mut w, KERNEL_TOLERANCE * tolerance);
                Ok((z, w, Work(0.0)))
            };
            Ok(gmres(&mut step, b, stop)?.0.x)
        } else if b.norm() > 0.0 {
            // P is the resolvent itself.
            self.inner += 1;
            motion_core::alive::worked();
            self.own_resolvent(pole, sigma, b)
        } else {
            Ok(Vec::new())
        }
    }

    /// The populations at `times` and the means at `horizons` of the state that starts as `rho0` (n × n row-major,
    /// the model basis) (module documentation). Err where a decomposition fails.
    pub fn run(&mut self, rho0: &[C64], times: &[f64], horizons: &[f64]) -> Result<Averaged, String> {
        // The shifts: 1/t on the decades from the shortest asked time to the longest.
        let asked = || times.iter().chain(horizons).copied().filter(|&t| t > 0.0);
        let (shortest, longest) = (asked().fold(f64::INFINITY, f64::min), asked().fold(0.0, f64::max));
        let mut poles = Vec::new();
        if longest > 0.0 {
            let mut t = shortest;
            while t < longest {
                poles.push(1.0 / t);
                t *= 10.0;
            }
            poles.push(1.0 / longest);
        }
        let mut space = Space { basis: Vec::new(), images: Vec::new(), h: Vec::new() };
        let start: Field = vec![rho0.to_vec()];
        space.push(self, start.clone());
        let mut previous: Option<Outputs> = None;
        let (mut passes, mut invariant) = (0, false);
        // The next size the outputs are read at: each reading decomposes H (m³), so the sizes grow by 2^{1/3}, the
        // growth that makes the readings' work in all, against that of the size that turns out to be needed, least
        // in the worst case (x²/(x − 1) at x = growth³ is least at x = 2).
        let mut due = 0usize;
        let mut share = 1.0;
        // The readings that have a change: (the space's size, the outputs' largest change).
        let mut readings: Vec<(usize, f64)> = Vec::new();
        let outputs = loop {
            let mut grew = false;
            for (pole, &sigma) in poles.iter().enumerate() {
                let last = space.basis.last().expect("the start").clone();
                // A vector is solved to the tolerance of what it adds to the space: of the share the last one added
                // (what a solve leaves wrong beyond that is all the next vector would be made of), no finer than
                // the share `push` takes as rounding.
                let tolerance = larger(KERNEL_TOLERANCE * share, UNIT_ROUNDOFF.sqrt());
                let mut x = self.resolvent(pole, sigma, &last, tolerance)?;
                trim(&mut x, tolerance);
                let added = space.push(self, x);
                if added > 0.0 {
                    grew = true;
                    share = added;
                }
            }
            passes += 1;
            if grew && space.basis.len() < due {
                continue;
            }
            due = ((space.basis.len() as f64) * 2f64.cbrt()).ceil() as usize;
            let mut out = space.outputs(self, &start, times, horizons)?;
            if let Some(p) = &previous {
                out.changes_from(p);
            }
            let settled = previous.is_some() && out.changes.iter().chain(out.means.iter().map(|m| &m.change)).all(|&c| c <= KERNEL_TOLERANCE);
            if !grew {
                // No shift adds a vector: the space is invariant, the reduced equation exact.
                invariant = true;
                out.changes.fill(0.0);
                out.means.iter_mut().for_each(|m| m.change = 0.0);
                break out;
            }
            if settled {
                break out;
            }
            // Stalled: the change no smaller than it was at half the space. Where the space works a doubling lowers
            // it; where it does not, what is left is what the solves leave wrong, and more vectors do not remove
            // it. The outputs stand with that change as their error.
            if previous.is_some() {
                let change = out.changes.iter().chain(out.means.iter().map(|m| &m.change)).fold(0.0, |a, b| larger(a, *b));
                let size = space.basis.len();
                let stalled = readings.iter().rev().find(|r: &&(usize, f64)| 2 * r.0 <= size).is_some_and(|r| !(change < r.1));
                if stalled {
                    break out;
                }
                readings.push((size, change));
            }
            previous = Some(out);
        };
        Ok(Averaged {
            rows: outputs.rows,
            changes: outputs.changes,
            roundings: outputs.roundings,
            means: outputs.means,
            slowest: outputs.slowest,
            columns: space.basis.len(),
            harmonics: self.lattice.coordinates.len(),
            passes,
            inner: self.inner,
            invariant,
        })
    }
}

/// The subspace: its orthonormal basis, A's images of it and H = Q†AQ (row-major over the basis, grown with it).
struct Space {
    basis: Vec<Field>,
    images: Vec<Field>,
    h: Vec<Vec<C64>>,
}

/// One pass's outputs.
struct Outputs {
    rows: Vec<Vec<f64>>,
    changes: Vec<f64>,
    roundings: Vec<f64>,
    means: Vec<Mean>,
    slowest: Option<f64>,
}

impl Outputs {
    /// Sets the changes from the pass before.
    fn changes_from(&mut self, before: &Outputs) {
        let change = |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0.0, |m, (x, y)| larger(m, (x - y).abs()));
        for ((c, row), old) in self.changes.iter_mut().zip(&self.rows).zip(&before.rows) {
            *c = change(row, old);
        }
        for (m, old) in self.means.iter_mut().zip(&before.means) {
            m.change = change(&m.populations, &old.populations);
        }
    }
}

impl Space {
    /// Adds x made orthogonal to the basis (twice) and its image; returns the share of x that was new, zero where
    /// nothing of x is left (less than √u of it: what remains is rounding) and nothing is added.
    fn push(&mut self, average: &mut Average, mut x: Field) -> f64 {
        let before = x.norm();
        if !(before > 0.0) {
            return 0.0;
        }
        for _ in 0..2 {
            for q in &self.basis {
                let c = q.dot(&x);
                x.axpy(-c, q);
            }
        }
        let after = x.norm();
        if !(after > UNIT_ROUNDOFF.sqrt() * before) {
            return 0.0;
        }
        x.scale(1.0 / after);
        let image = average.apply(&x);
        let m = self.basis.len();
        for (row, q) in self.h.iter_mut().zip(&self.basis) {
            row.push(q.dot(&image));
        }
        let mut new: Vec<C64> = self.images.iter().map(|a| x.dot(a)).collect();
        new.push(x.dot(&image));
        debug_assert_eq!(new.len(), m + 1);
        self.h.push(new);
        self.basis.push(x);
        self.images.push(image);
        after / before
    }

    /// The outputs of the reduced equation (module documentation); the changes zero until set. The trace's carrier
    /// joins the basis here, made orthogonal to it (left out where the basis holds it already to rounding).
    fn outputs(&self, average: &mut Average, start: &Field, times: &[f64], horizons: &[f64]) -> Result<Outputs, String> {
        let n = average.n;
        let mut carrier: Field = vec![vec![C64::ZERO; n * n]];
        for s in 0..n {
            carrier[0][s * n + s] = C64::ONE;
        }
        let whole = carrier.norm();
        for _ in 0..2 {
            for q in &self.basis {
                let c = q.dot(&carrier);
                carrier.axpy(-c, q);
            }
        }
        let left = carrier.norm();
        let with_carrier = left > UNIT_ROUNDOFF.sqrt() * whole;
        let mut basis: Vec<&Field> = self.basis.iter().collect();
        let mut h_rows = self.h.clone();
        if with_carrier {
            carrier.scale(1.0 / left);
            let image = average.apply(&carrier);
            for (row, q) in h_rows.iter_mut().zip(&self.basis) {
                row.push(q.dot(&image));
            }
            let mut new: Vec<C64> = self.images.iter().map(|a| carrier.dot(a)).collect();
            new.push(carrier.dot(&image));
            h_rows.push(new);
            basis.push(&carrier);
        }
        let m = basis.len();
        let mut h = Mat::zeros(m, m);
        for (i, row) in h_rows.iter().enumerate() {
            h.data[i * m..(i + 1) * m].copy_from_slice(row);
        }
        let (h_norm, _) = h.norm_frobenius();
        let (e, _) = eig_no_kappa(&h).map_err(|e| format!("约化方程的本征分解失败（{} 维，{} 次迭代）", e.dimension, e.iterations))?;
        // y(0) = Q†X(0); c = S⁻¹y(0).
        let y0: Vec<C64> = basis.iter().map(|q| q.dot(start)).collect();
        let (c, _) = e.left.apply(&y0);
        // A growing Ritz value reflected.
        let theta: Vec<C64> = e.values.iter().map(|z| if z.re > 0.0 { C64::new(-z.re, z.im) } else { *z }).collect();
        // Per harmonic that holds a diagonal: B_v[s][h] = Σ_j (q_j)_v[s, s]·S[j][h]·c_h.
        let harmonics = basis.iter().map(|q| q.len()).max().unwrap_or(0);
        let mut readouts: Vec<(f64, Vec<C64>)> = Vec::new();
        for v in 0..harmonics {
            if basis.iter().all(|q| q.get(v).is_none_or(|b| b.is_empty())) {
                continue;
            }
            let mut b = vec![C64::ZERO; n * m];
            for (j, q) in basis.iter().enumerate() {
                let Some(block) = q.get(v).filter(|b| !b.is_empty()) else { continue };
                for s in 0..n {
                    let d = block[s * n + s];
                    if d == C64::ZERO {
                        continue;
                    }
                    for k in 0..m {
                        b[s * m + k] = b[s * m + k].mul_add(d, e.right.data[j * m + k]);
                    }
                }
            }
            for s in 0..n {
                for k in 0..m {
                    b[s * m + k] = b[s * m + k] * c[k];
                }
            }
            if b.iter().any(|z| *z != C64::ZERO) {
                readouts.push((average.lattice.omega[v], b));
            }
        }
        let weights = |t: f64| -> Vec<C64> { theta.iter().map(|z| z.scale(t).exp()).collect() };
        let rows: Vec<Vec<f64>> = times
            .par_iter()
            .map(|&t| {
                let w = weights(t);
                let mut p = vec![0.0; n];
                for (omega, b) in &readouts {
                    let phase = C64::cis(-omega * t);
                    for s in 0..n {
                        let sum = b[s * m..(s + 1) * m].iter().zip(&w).fold(C64::ZERO, |a, (x, y)| a.mul_add(*x, *y));
                        p[s] += (phase * sum).re;
                    }
                }
                p
            })
            .collect();
        // The decomposition's rounding: a mode's value moves by u·‖H‖ times its condition ‖s_k‖‖l_k‖, so at t what
        // the populations hold of it moves by that times t; its vectors by u times the condition.
        let condition: Vec<f64> = (0..m)
            .map(|k| {
                let right: f64 = (0..m).map(|j| e.right.data[j * m + k].norm_sqr()).sum();
                let left: f64 = e.left.data[k * m..(k + 1) * m].iter().map(|z| z.norm_sqr()).sum();
                (right * left).sqrt()
            })
            .collect();
        let held: Vec<f64> = (0..m).map(|k| readouts.iter().map(|(_, b)| (0..n).fold(0.0, |a, s| larger(a, b[s * m + k].abs()))).fold(0.0, larger)).collect();
        let rounding = |t: f64| UNIT_ROUNDOFF * (0..m).map(|k| condition[k] * held[k] * (1.0 + h_norm * t) * (theta[k].re * t).exp()).sum::<f64>();
        // The means: the state at T, each element's laboratory turning averaged over the run.
        let means = horizons
            .iter()
            .map(|&t| {
                let w = weights(t);
                // The basis' coefficients at T: y = S·(e^{θT}∘c).
                let scaled: Vec<C64> = w.iter().zip(&c).map(|(a, b)| *a * *b).collect();
                let (y, _) = e.right.apply(&scaled);
                // Every harmonic's element (s, s′) at T, its turning in the laboratory, ω_h + f_s − f_s′, averaged
                // over the run (module documentation, "the outputs").
                let mut density = Mat::zeros(n, n);
                let blocks = basis.iter().map(|q| q.len()).max().unwrap_or(0);
                for hb in 0..blocks {
                    let mut sum = vec![C64::ZERO; n * n];
                    let mut any = false;
                    for (q, yj) in basis.iter().zip(&y) {
                        if let Some(block) = q.get(hb).filter(|b| !b.is_empty()) {
                            any = true;
                            for (x, z) in sum.iter_mut().zip(block) {
                                *x = x.mul_add(*z, *yj);
                            }
                        }
                    }
                    if !any {
                        continue;
                    }
                    let omega = average.lattice.omega[hb];
                    for s in 0..n {
                        for s2 in 0..n {
                            let z = sum[s * n + s2];
                            if z != C64::ZERO {
                                let turning = omega + average.rates[s] - average.rates[s2];
                                density.data[s * n + s2] = density.data[s * n + s2].mul_add(z, window(turning, t));
                            }
                        }
                    }
                }
                let populations = (0..n).map(|s| density.data[s * n + s].re).collect();
                Mean { time: t, populations, density, change: 0.0, rounding: rounding(t) }
            })
            .collect();
        // The slowest decay among the modes the populations hold above the tolerance; a mode whose decay over the
        // longest asked time moves no population by the tolerance is conserved over the run, not a relaxation.
        let longest = times.iter().chain(horizons).copied().fold(0.0, larger);
        let own = readouts.iter().find(|(omega, _)| *omega == 0.0).map(|(_, b)| b);
        let slowest = own.and_then(|b| {
            (0..m)
                .filter(|&k| (0..n).any(|s| b[s * m + k].abs() >= KERNEL_TOLERANCE && -theta[k].re * longest * b[s * m + k].abs() >= KERNEL_TOLERANCE))
                .map(|k| -theta[k].re)
                .min_by(f64::total_cmp)
        });
        Ok(Outputs { changes: vec![0.0; rows.len()], roundings: times.iter().map(|&t| rounding(t)).collect(), rows, means, slowest })
    }
}
