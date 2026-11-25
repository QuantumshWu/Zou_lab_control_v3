//! Photons and recoil (spec `14_step.md` §6; owner of "光子、反冲", `20_ownership.md` §1).
//!
//! - The channel values at the jump: three nodes take the Lagrange parabola L(u*) of their three values, one node the
//!   middle's L(0); each beat component on its exact phase at the jump (`Channel::components`). A class's common phase
//!   is not in the photon (it drops out of every ‖·‖²).
//! - The source drawn by its own Σ_a‖L_{c,a}(u*)ψ‖², normalized; a split model's channels are L′_c P_b, each one's
//!   columns in one part, so a source is (class, part) (`sources`).
//! - The direction n̂ drawn from the class's dipole pattern tr G − n̂ᵀ Re(G) n̂ (G_ab = ⟨u_a|u_b⟩, u_a = L_{c,a}ψ on the
//!   emission axes a), by exact rejection from the uniform sphere; the polarization e ⟂ n̂ of the two by ‖Σ_a e_a u_a‖²;
//!   the landing state f/‖f‖, f = Σ_a e_a u_a.
//! - The recoil −k_c·n̂, k_c `Class::wave_number`; the absorbed momentum the class's conditional mean
//!   Σ_a Im⟨u_a|∇u_a⟩/Σ_a‖u_a‖², as far as one absorbed photon's momentum goes (`Class::absorbed`); the rest of the
//!   absorption's mean and second moment the step carries (`noise.rs`).
//! - The photon's form is computed on the nodes once; no separate exact photon node.

use motion_core::{Mat, Stream, Vec3, Work, C64, COMPLEX, DIVISION, ELEMENTARY, MOVED};
use motion_model::{Channel, Class, Node};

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
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ChannelAt {
    pub class: usize,
    pub axis: usize,
    pub part: Option<usize>,
    pub value: Mat,
    pub gradient: [Mat; 3],
}

/// The part (an index into `parts`) holding a channel's first nonzero column; none unsplit.
fn part_of(channel: &Channel, parts: Option<&[Vec<usize>]>) -> Option<usize> {
    let parts = parts?;
    let n = channel.components.first()?.value.cols;
    let column = (0..n).find(|&j| channel.components.iter().any(|c| (0..c.value.rows).any(|i| c.value[(i, j)] != C64::ZERO)))?;
    parts.iter().position(|p| p.contains(&column))
}

/// The channels at the step fraction of `lagrange` and `phases`: Σ_j ℓ_j Σ_k e^{−iΩ_k t}·L_{j,k} over the step's nodes
/// (one or three) and the beat components. Precondition: the nodes of one model (the same channels); `phases[k]` slot
/// k's phase at the time; `parts` the split's parts when split. Work: per node, channel and component 4n² `COMPLEX`.
pub(crate) fn channels_at(nodes: &[&Node], lagrange: &[f64], phases: &[C64], parts: Option<&[Vec<usize>]>) -> (Vec<ChannelAt>, Work) {
    let n = nodes[0].dimension();
    let zero = || Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
    let mut out: Vec<ChannelAt> = nodes[0]
        .channels()
        .iter()
        .map(|c| ChannelAt { class: c.class, axis: c.axis, part: part_of(c, parts), value: zero(), gradient: [zero(), zero(), zero()] })
        .collect();
    let mut work = MOVED * (4 * n * n * out.len()) as f64;
    for (node, &l) in nodes.iter().zip(lagrange) {
        if l == 0.0 {
            continue;
        }
        for (o, c) in out.iter_mut().zip(node.channels()) {
            for part in &c.components {
                let f = phases[part.slot].scale(l);
                for (e, v) in o.value.data.iter_mut().zip(&part.value.data) {
                    *e = e.mul_add(f, *v);
                }
                for i in 0..3 {
                    for (e, v) in o.gradient[i].data.iter_mut().zip(&part.gradient[i].data) {
                        *e = e.mul_add(f, *v);
                    }
                }
                work += 4.0 * COMPLEX * (n * n) as f64;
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
/// channel n² `COMPLEX`, the draws' `ELEMENTARY`s.
pub(crate) fn emit(channels: &[ChannelAt], classes: &[Class], x: &[C64], stream: &mut Stream) -> Result<(Photon, Work), String> {
    let n = x.len();
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let mut work = 0.0;
    // Per source the amplitudes u_a per axis and their weight.
    let mut options: Vec<(usize, Option<usize>, [Vec<C64>; 3], f64)> = Vec::new();
    for (class, part) in sources(channels) {
        let mut u: [Vec<C64>; 3] = [vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n]];
        for c in channels.iter().filter(|c| c.class == class && c.part == part) {
            let (v, _) = c.value.apply(x);
            for (e, f) in u[c.axis].iter_mut().zip(&v) {
                *e += *f;
            }
            work += COMPLEX * (n * n) as f64;
        }
        let weight: f64 = u.iter().map(|ua| ua.iter().map(|c| c.norm_sqr()).sum::<f64>()).sum::<f64>() / norm;
        options.push((class, part, u, weight));
    }
    let total: f64 = options.iter().map(|o| o.3).sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err("a jump with no photon to emit".into());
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
    // The pattern: G_ab = ⟨u_a|u_b⟩.
    let mut g = [[C64::ZERO; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            g[a][b] = inner(&u[a], &u[b]);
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
    let field = |e: &Vec3| -> Vec<C64> { (0..n).map(|s| u[0][s].scale(e[0]) + u[1][s].scale(e[1]) + u[2][s].scale(e[2])).collect() };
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
            let (du, _) = c.gradient[i].apply(x);
            absorbed[i] += inner(&u[c.axis], &du).im;
            work += COMPLEX * (n * n + n) as f64;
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
