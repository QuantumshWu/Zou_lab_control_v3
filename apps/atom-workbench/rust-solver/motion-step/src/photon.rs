//! Photons and recoil (spec `14_step.md` §6; owner of "光子、反冲", `20_ownership.md` §1).
//!
//! - The channel values at the jump: three nodes take the Lagrange parabola L(u*) of their three values, one node the
//!   middle's L(0); each beat component on its exact phase at the jump (`Channel::components`). A class's common phase
//!   is not in the photon (it drops out of every ‖·‖²).
//! - The source drawn by its own Σ_a‖L_{c,a}(u*)ψ‖², normalized; a split model's channels are L′_c P_b, each one's
//!   columns in one part, so a source is (class, part) (`sources`).
//! - The channels' axes are the spherical components q (12 §5.5); u_a = Σ_q W_aq L_{c,q}ψ on the lab axes (`Atom::lab_map`).
//! - The direction n̂ drawn from the class's dipole pattern tr G − n̂ᵀ Re(G) n̂ (G_ab = ⟨u_a|u_b⟩ on the lab axes, the
//!   emission axes a), by exact rejection from the uniform sphere; the polarization e ⟂ n̂ of the two by ‖Σ_a e_a u_a‖²;
//!   the landing state f/‖f‖, f = Σ_a e_a u_a.
//! - The recoil −k_c·n̂, k_c `Class::wave_number`; the absorbed momentum the class's conditional mean
//!   Σ_a Im⟨u_a|∇u_a⟩/Σ_a‖u_a‖², as far as one absorbed photon's momentum goes (`Class::absorbed`); the rest of the
//!   absorption's mean and second moment the step carries (`noise.rs`).
//! - The photon's form is computed on the nodes once; no separate exact photon node.

use motion_core::{Stream, Vec3, Work, C64, COMPLEX, DIVISION, ELEMENTARY, MOVED};
use motion_model::{Class, Node, NodeLayout, Split};

/// One jump's photon (spec §6).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Photon {
    /// The class (an index into `Model::classes`) and, split, the part.
    pub class: usize,
    pub part: Option<usize>,
    /// The recoil and the absorbed momentum, as wave numbers (1/µm).
    pub recoil: Vec3,
    pub absorbed: Vec3,
    /// The landing state f/‖f‖ on P.
    pub state: Vec<C64>,
    /// k_c (rad/µm), for the run's mean k² (`Outcome::photon_k2`).
    pub wave_number: f64,
}

/// One channel at a time of the step: its class, its axis, the part its columns lie in (split models: a channel is
/// L′_c P_b, its columns in one part), L and ∇L (spec §6).
///
/// L and its gradients on the channel's entries (b, a), row-major (the layout's, `ChannelLayout`): the channels' own
/// sparsity (AUDIT2_FINAL E14; before, four dense n × n matrices a channel, cleared and applied whole).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ChannelAt<'a> {
    pub class: usize,
    pub axis: usize,
    pub part: Option<usize>,
    /// The states' number n.
    pub n: usize,
    /// The entries (b, a).
    pub at: &'a [(u16, u16)],
    /// Per entry its four values: L, ∂_xL, ∂_yL, ∂_zL (entry-major).
    pub v: Vec<C64>,
}

impl ChannelAt<'_> {
    /// u = Mx, M = L (`which` 0) or ∂_iL (`which` 1 + i). Work: a `COMPLEX` an entry.
    pub fn apply(&self, which: usize, x: &[C64]) -> (Vec<C64>, Work) {
        let mut u = vec![C64::ZERO; self.n];
        for (&(b, a), v) in self.at.iter().zip(self.v.chunks_exact(4)) {
            u[b as usize] = u[b as usize].mul_add(v[which], x[a as usize]);
        }
        (u, Work(COMPLEX * self.at.len() as f64))
    }
}

/// The channels' layout of a model, made once a run (`Context::of`): per (class, spherical axis q, part) its entries,
/// the union of its components' (b, a), row-major; per component its channel and its entries' places there. A split
/// model's component lies in one part (12 §6.1): its part is `Split::part_of` of an element's source a.
#[derive(Clone, Debug)]
pub(crate) struct ChannelLayout {
    n: usize,
    channels: Vec<(usize, usize, Option<usize>, Vec<(u16, u16)>)>,
    /// Per class and component: its channel and its entries' places in the channel's entries.
    places: Vec<Vec<(usize, Vec<u32>)>>,
    /// Per channel its elements in the node's flat jump elements (`Node::jumps`), for the diffusion's one pass
    /// (`noise::diffusion`, LIMIT_F §37.2): (element, slot, b, a), channel by channel, within one the components' order
    /// and each component's elements' order; channel o's are `list[ranges[o]..ranges[o + 1]]`.
    list: Vec<(u32, u32, u16, u16)>,
    ranges: Vec<u32>,
}

impl ChannelLayout {
    /// The layout of the node layout `layout` on the split `split`. Work: none counted (set-up).
    pub fn of(layout: &NodeLayout, split: &Split) -> ChannelLayout {
        let n = layout.n;
        let mut channels: Vec<(usize, usize, Option<usize>, Vec<(u16, u16)>)> = Vec::new();
        let mut of: Vec<Vec<usize>> = Vec::new();
        for (class, cl) in layout.classes.iter().enumerate() {
            let mut row = Vec::with_capacity(cl.components.len());
            for c in &cl.components {
                let part = if split.split { c.entries.first().and_then(|&(_, a)| split.part_of(a as usize)).map(|p| p as usize) } else { None };
                let axis = c.axis as usize;
                let at = match channels.iter().position(|o| o.0 == class && o.1 == axis && o.2 == part) {
                    Some(i) => i,
                    None => {
                        channels.push((class, axis, part, Vec::new()));
                        channels.len() - 1
                    }
                };
                channels[at].3.extend_from_slice(&c.entries);
                row.push(at);
            }
            of.push(row);
        }
        let mut place = vec![u32::MAX; n * n];
        let mut places: Vec<Vec<(usize, Vec<u32>)>> = of.iter().map(|row| row.iter().map(|&o| (o, Vec::new())).collect()).collect();
        for (o, channel) in channels.iter_mut().enumerate() {
            channel.3.sort_unstable();
            channel.3.dedup();
            for (i, &(b, a)) in channel.3.iter().enumerate() {
                place[b as usize * n + a as usize] = i as u32;
            }
            for (class, cl) in layout.classes.iter().enumerate() {
                for (k, c) in cl.components.iter().enumerate() {
                    if of[class][k] == o {
                        places[class][k].1 = c.entries.iter().map(|&(b, a)| place[b as usize * n + a as usize]).collect();
                    }
                }
            }
            for &(b, a) in &channel.3 {
                place[b as usize * n + a as usize] = u32::MAX;
            }
        }
        let mut ranges = vec![0u32; channels.len() + 1];
        let mut list = Vec::new();
        for (o, range) in ranges[1..].iter_mut().enumerate() {
            for (class, cl) in layout.classes.iter().enumerate() {
                for (k, c) in cl.components.iter().enumerate() {
                    if of[class][k] == o {
                        list.extend(c.entries.iter().enumerate().map(|(e, &(b, a))| (c.start + e as u32, c.slot, b, a)));
                    }
                }
            }
            *range = list.len() as u32;
        }
        ChannelLayout { n, channels, places, list, ranges }
    }

    /// One channel (class, axis, part) on n states with its elements `list` (tests).
    #[cfg(test)]
    pub fn single(n: usize, class: usize, axis: usize, part: Option<usize>, list: Vec<(u32, u32, u16, u16)>) -> ChannelLayout {
        let entries = list.iter().map(|e| (e.2, e.3)).collect();
        let ranges = vec![0, list.len() as u32];
        ChannelLayout { n, channels: vec![(class, axis, part, entries)], places: Vec::new(), list, ranges }
    }

    /// The channels' number.
    pub fn count(&self) -> usize {
        self.channels.len()
    }

    /// Channel o's source (class, part), its spherical axis q and its elements in the node's flat jump elements
    /// (`list`).
    pub fn elements(&self, o: usize) -> (usize, Option<usize>, usize, &[(u32, u32, u16, u16)]) {
        let c = &self.channels[o];
        (c.0, c.2, c.1, &self.list[self.ranges[o] as usize..self.ranges[o + 1] as usize])
    }
}

/// The channels at the step fraction of `lagrange` and `phases`: Σ_j ℓ_j Σ_k e^{−iΩ_k t}·L_{j,k} over the step's nodes
/// (one or three) and the beat components (`Node::component`, sparse: each element (b, a) of a component on its slot),
/// gathered per (class, spherical axis q, part) on the channel's entries of `layout` (`Sparse`; each entry summed in
/// the order the dense matrices were, so the channels and what they apply are the same bit for bit). Precondition: the
/// nodes of the layout's model; `phases[k]` slot k's phase at the time. Work: per node and element 4 `COMPLEX`, the
/// channels' entries moved.
pub(crate) fn channels_at<'a>(layout: &'a ChannelLayout, nodes: &[&Node], lagrange: &[f64], phases: &[C64]) -> (Vec<ChannelAt<'a>>, Work) {
    let n = layout.n;
    let mut work = 0.0;
    let mut out: Vec<ChannelAt> = layout
        .channels
        .iter()
        .map(|(class, axis, part, at)| {
            work += 4.0 * MOVED * at.len() as f64;
            ChannelAt { class: *class, axis: *axis, part: *part, n, at, v: vec![C64::ZERO; 4 * at.len()] }
        })
        .collect();
    for (node, &l) in nodes.iter().zip(lagrange) {
        if l == 0.0 {
            continue;
        }
        for (class, row) in layout.places.iter().enumerate() {
            for (k, (o, places)) in row.iter().enumerate() {
                let (c, values, gradients) = node.component(class, k);
                let f = phases[c.slot as usize].scale(l);
                let o = &mut out[*o];
                for (e, &i) in places.iter().enumerate() {
                    let v = &mut o.v[4 * i as usize..4 * i as usize + 4];
                    v[0] = v[0].mul_add(f, values[e]);
                    for g in 0..3 {
                        v[1 + g] = v[1 + g].mul_add(f, gradients[e][g]);
                    }
                }
                work += 4.0 * COMPLEX * places.len() as f64;
            }
        }
    }
    (out, Work(work))
}

/// ⟨a|b⟩.
pub(crate) fn inner(a: &[C64], b: &[C64]) -> C64 {
    a.iter().zip(b).fold(C64::ZERO, |s, (x, y)| s.mul_add(x.conj(), *y))
}

/// The jump sources: every distinct (class, part) of the channels, in the channels' order.
pub(crate) fn sources(channels: &[ChannelAt]) -> Vec<(usize, Option<usize>)> {
    let mut out: Vec<(usize, Option<usize>)> = Vec::new();
    for c in channels {
        if !out.contains(&(c.class, c.part)) {
            out.push((c.class, c.part));
        }
    }
    out
}

/// The photon of a jump from the channels at the jump's time (spec §6). Owner: "光子、反冲". Precondition: `stream`
/// the jump's `Jump(j)` stream after its threshold; x the state at u*; some source with a positive weight.
/// Guarantee: the source (class, part) by its weight, the direction by its dipole pattern, the polarization by its
/// weight; Err where no source has a positive finite weight (the model's decay and its photons contradict). Work: per
/// channel its entries' `COMPLEX`, the draws' `ELEMENTARY`s.
pub(crate) fn emit(channels: &[ChannelAt], classes: &[Class], lab: &[[C64; 3]; 3], x: &[C64], stream: &mut Stream) -> Result<(Photon, Work), String> {
    let n = x.len();
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let mut work = 0.0;
    // Per source the amplitudes u_a per axis and their weight.
    let mut options: Vec<(usize, Option<usize>, [Vec<C64>; 3], f64)> = Vec::new();
    for (class, part) in sources(channels) {
        let mut u: [Vec<C64>; 3] = [vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n]];
        for c in channels.iter().filter(|c| c.class == class && c.part == part) {
            let (v, w) = c.apply(0, x);
            for (e, f) in u[c.axis].iter_mut().zip(&v) {
                *e += *f;
            }
            work += w.0 + n as f64;
        }
        let weight: f64 = u.iter().map(|ua| ua.iter().map(|c| c.norm_sqr()).sum::<f64>()).sum::<f64>() / norm;
        options.push((class, part, u, weight));
    }
    let total: f64 = options.iter().map(|o| o.3).sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err("一次跳变没有可发射的光子".into());
    }
    let mut pick = stream.uniform() * total;
    let mut chosen = options.len() - 1;
    for (i, o) in options.iter().enumerate() {
        if pick < o.3 {
            chosen = i;
            break;
        }
        pick -= o.3;
    }
    let (class, part, u, _) = options.swap_remove(chosen);
    // The amplitudes on the lab axes: u_a = Σ_q W_aq·u_q (`Atom::lab_map`, the one map; the channels' axes are the
    // spherical components q = −1, 0, +1, 12 §5.5).
    let ul: [Vec<C64>; 3] = std::array::from_fn(|a| (0..n).map(|s| (0..3).fold(C64::ZERO, |acc, q| acc.mul_add(lab[a][q], u[q][s]))).collect());
    work += 9.0 * COMPLEX * n as f64;
    // The pattern: G_ab = ⟨u_a|u_b⟩ on the lab axes.
    let mut g = [[C64::ZERO; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            g[a][b] = inner(&ul[a], &ul[b]);
        }
    }
    work += 9.0 * COMPLEX * n as f64;
    let trace = g[0][0].re + g[1][1].re + g[2][2].re;
    let direction = loop {
        let (c, phi) = (2.0 * stream.uniform() - 1.0, std::f64::consts::TAU * stream.uniform());
        let s = (1.0 - c * c).max(0.0).sqrt();
        let d = [s * phi.cos(), s * phi.sin(), c];
        let mut along = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                along += d[a] * g[a][b].re * d[b];
            }
        }
        work += 3.0 * ELEMENTARY + 30.0;
        if stream.uniform() * trace <= trace - along {
            break d;
        }
    };
    // Two polarizations orthonormal to n̂.
    let helper = if direction[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let cross = |a: &Vec3, b: &Vec3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mut e1 = cross(&direction, &helper);
    let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    e1 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    let e2 = cross(&direction, &e1);
    let field = |e: &Vec3| -> Vec<C64> { (0..n).map(|s| ul[0][s].scale(e[0]) + ul[1][s].scale(e[1]) + ul[2][s].scale(e[2])).collect() };
    let (f1, f2) = (field(&e1), field(&e2));
    let (w1, w2) = (f1.iter().map(|c| c.norm_sqr()).sum::<f64>(), f2.iter().map(|c| c.norm_sqr()).sum::<f64>());
    let f = if stream.uniform() * (w1 + w2) < w1 { (f1, w1) } else { (f2, w2) };
    work += 12.0 * n as f64 + 2.0 * ELEMENTARY + 3.0 * DIVISION;
    let scale = 1.0 / f.1.sqrt();
    let state: Vec<C64> = f.0.iter().map(|c| c.scale(scale)).collect();
    // The absorbed momentum: the class's conditional mean, bounded by one photon's.
    let mut absorbed = [0.0; 3];
    let rate: f64 = u.iter().map(|ua| ua.iter().map(|c| c.norm_sqr()).sum::<f64>()).sum();
    for c in channels.iter().filter(|c| c.class == class && c.part == part) {
        for i in 0..3 {
            let (du, w) = c.apply(1 + i, x);
            absorbed[i] += inner(&u[c.axis], &du).im;
            work += w.0 + COMPLEX * n as f64;
        }
    }
    let bound = classes[class].absorbed;
    absorbed = absorbed.map(|a| a / rate);
    let size = (absorbed[0] * absorbed[0] + absorbed[1] * absorbed[1] + absorbed[2] * absorbed[2]).sqrt();
    if size > bound {
        absorbed = absorbed.map(|a| a * bound / size);
    }
    let k = classes[class].wave_number;
    let recoil = direction.map(|d| -k * d);
    Ok((Photon { class, part, recoil, absorbed, state, wave_number: k }, Work(work)))
}

#[cfg(test)]
mod tests;
