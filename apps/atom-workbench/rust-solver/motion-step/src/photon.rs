//! Photons and recoil (spec `14_step.md` §6; owner of "光子、反冲", `20_ownership.md` §1).
//!
//! - The channel values at the jump: the middle node's, each beat component on its exact phase at the jump, u = Lx summed
//!   straight from the node's jump elements (`ChannelLayout`). A class's common phase is not in the photon (it drops out
//!   of every ‖·‖²).
//! - The source drawn by its own Σ_a‖L_{c,a}(u*)ψ‖², normalized; a split model's channels are Q_r L′_c P_b, each one's
//!   columns in one part and its rows in one, so a source is (class, part, landing part) (`ChannelLayout::elements`).
//! - The channels' axes are the spherical components q (12 §5.5); u_a = Σ_q W_aq L_{c,q}ψ on the lab axes (`Atom::lab_map`).
//! - The direction n̂ drawn from the class's dipole pattern tr G − n̂ᵀ Re(G) n̂ (G_ab = ⟨u_a|u_b⟩ on the lab axes, the
//!   emission axes a), by exact rejection from the uniform sphere; the polarization e ⟂ n̂ of the two by ‖Σ_a e_a u_a‖²;
//!   the landing state f/‖f‖, f = Σ_a e_a u_a.
//! - The recoil −k_c·n̂, k_c `Class::wave_number`; the absorbed momentum the class's conditional mean
//!   Σ_a Im⟨u_a|∇u_a⟩/Σ_a‖u_a‖², as far as one absorbed photon's momentum goes (`Class::absorbed`); the rest of the
//!   absorption's mean and second moment the step carries (`noise.rs`).
//! - The photon's form is computed on the nodes once; no separate exact photon node.

use motion_atom::{Atom, Manifold, GROUND, STATES};
use motion_core::units::{D_LINES_UM, SPEED_OF_LIGHT};
use motion_core::{Stream, Vec3, Work, C64, COMPLEX, DIVISION, ELEMENTARY};
use motion_model::{Class, NodeLayout, Split};

/// The lines a photon is counted on (`Reading::photons`, `Outcome::photons`): 780 nm (D2, 5P₃/₂) first, then 795 nm
/// (D1, 5P₁/₂).
pub const LINES: usize = 2;

/// Per photon class (`Model::classes`) the line its photons are counted on, an index into `LINES` -- 0 the D2 line
/// (780 nm), 1 the D1 line (795 nm) -- or none (module documentation of `Reading::photons`). A class's photon frequency
/// is ω = k_c·c (`Class::wave_number`, the lab frequency the photon carries by energy conservation: the absorbed light's
/// plus the ground states' difference); it is on a line where its wavelength lies in the band the light on D1/D2 may
/// have (`D_LINES_UM`, the contract's), and on the line whose transitions are nearer: D1 below the middle between the
/// D1 transitions' highest and the D2 transitions' lowest frequency (the atom's own ω_eg, `Atom::transition_frequencies`),
/// D2 above it. Outside the band -- the tweezer's light scattered, at the tweezer's wavelength -- none: neither a 780 nm
/// nor a 795 nm photon. Work: none counted (set-up, once a run).
pub(crate) fn lines_of(classes: &[Class], atom: &Atom) -> Vec<Option<usize>> {
    let (mut d1, mut d2) = (f64::NEG_INFINITY, f64::INFINITY);
    for e in GROUND..STATES {
        for g in 0..GROUND {
            let w = atom.transition_frequencies[(g, e)];
            match atom.states[e].manifold {
                Manifold::D1 => d1 = d1.max(w),
                Manifold::D2 => d2 = d2.min(w),
                Manifold::Ground => {}
            }
        }
    }
    let middle = 0.5 * (d1 + d2);
    classes
        .iter()
        .map(|c| {
            let wavelength = std::f64::consts::TAU / c.wave_number;
            (D_LINES_UM.0..=D_LINES_UM.1).contains(&wavelength).then(|| if c.wave_number * SPEED_OF_LIGHT < middle { 1 } else { 0 })
        })
        .collect()
}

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

/// The channels' layout of a model, made once a run (`Context::of`): its channels, one per (class, spherical axis q,
/// part, landing part) in the components' order, and per channel its elements in the node's flat jump elements. A
/// split model's channel is Q_r L′_c P_b: its columns in one part b (12 §6.1, `Split::part_of` of an element's source
/// a) and its rows in one part r (of its row b), so a jump lands in one part. The reduction drops the coherences
/// between the parts (they turn at the hyperfine splitting); a landing on both parts at once would carry one on,
/// O(S) in the amplitude. Cut by the landing part, the decay Σ_r (Q_r L′P_b)†(Q_r L′P_b) = (L′P_b)†(L′P_b) and every
/// part's own density matrix are the same; only the coherence between the parts after a jump differs, of the order the
/// reduction leaves to the model-error reading (module `split`). Without a split, one part: (class, axis).
#[derive(Clone, Debug)]
pub(crate) struct ChannelLayout {
    /// Per channel (class, axis, part, landing part).
    channels: Vec<(usize, usize, Option<usize>, Option<usize>)>,
    /// Per channel its elements in the node's flat jump elements (`Node::jumps`), read by the diffusion's one pass and
    /// the photon (`noise::diffusion`, `emit`; LIMIT_F §37.2, §53.3): (element, slot, b, a), channel by channel, within
    /// one the components' order and each component's elements' order; channel o's are `list[ranges[o]..ranges[o + 1]]`.
    list: Vec<(u32, u32, u16, u16)>,
    ranges: Vec<u32>,
}

impl ChannelLayout {
    /// The layout of the node layout `layout` on the split `split`. Work: none counted (set-up).
    pub fn of(layout: &NodeLayout, split: &Split) -> ChannelLayout {
        let part = |s: u16| -> Option<usize> { split.part_of(s as usize).map(|p| p as usize) };
        let mut channels: Vec<(usize, usize, Option<usize>, Option<usize>)> = Vec::new();
        let mut lists: Vec<Vec<(u32, u32, u16, u16)>> = Vec::new();
        for (class, cl) in layout.classes.iter().enumerate() {
            for c in &cl.components {
                for (e, &(b, a)) in c.entries.iter().enumerate() {
                    let key = (class, c.axis as usize, part(a), part(b));
                    let at = match channels.iter().position(|o| *o == key) {
                        Some(i) => i,
                        None => {
                            channels.push(key);
                            lists.push(Vec::new());
                            channels.len() - 1
                        }
                    };
                    lists[at].push((c.start + e as u32, c.slot, b, a));
                }
            }
        }
        let mut ranges = vec![0u32];
        let mut list = Vec::new();
        for l in lists {
            list.extend(l);
            ranges.push(list.len() as u32);
        }
        ChannelLayout { channels, list, ranges }
    }

    /// One channel (class, axis, part) with its elements `list` (tests).
    #[cfg(test)]
    pub fn single(class: usize, axis: usize, part: Option<usize>, list: Vec<(u32, u32, u16, u16)>) -> ChannelLayout {
        let ranges = vec![0, list.len() as u32];
        ChannelLayout { channels: vec![(class, axis, part, None)], list, ranges }
    }

    /// Channels (class, axis, part) with their elements (tests).
    #[cfg(test)]
    pub fn of_channels(channels: Vec<((usize, usize, Option<usize>), Vec<(u32, u32, u16, u16)>)>) -> ChannelLayout {
        let mut layout = ChannelLayout { channels: Vec::new(), list: Vec::new(), ranges: vec![0] };
        for (key, list) in channels {
            layout.channels.push((key.0, key.1, key.2, None));
            layout.list.extend(list);
            layout.ranges.push(layout.list.len() as u32);
        }
        layout
    }

    /// The channels' number.
    pub fn count(&self) -> usize {
        self.channels.len()
    }

    /// Channel o's source (class, part, landing part), its spherical axis q and its elements in the node's flat jump
    /// elements (`list`).
    pub fn elements(&self, o: usize) -> ((usize, Option<usize>, Option<usize>), usize, &[(u32, u32, u16, u16)]) {
        let c = &self.channels[o];
        ((c.0, c.2, c.3), c.1, &self.list[self.ranges[o] as usize..self.ranges[o + 1] as usize])
    }
}

/// ⟨a|b⟩.
pub(crate) fn inner(a: &[C64], b: &[C64]) -> C64 {
    a.iter().zip(b).fold(C64::ZERO, |s, (x, y)| s.mul_add(x.conj(), *y))
}

/// The work area of `emit` on this thread: per source met ((class, part, landing part), weight) and its amplitudes u_q (3n numbers a
/// source, `amps` from 3n·k), the amplitudes on the lab axes (3n), the two polarizations' fields (2n) and the chosen
/// source's gradients ∂_iu (3n) -- sized by the jump at hand and kept from jump to jump (no fixed capacity, no
/// allocation once grown). No number carries from one call to the next.
#[derive(Default)]
struct EmitArea {
    sources: Vec<((usize, Option<usize>, Option<usize>), f64)>,
    amps: Vec<C64>,
    lab: Vec<C64>,
    fields: Vec<C64>,
    du: Vec<C64>,
}

thread_local! {
    static AREA: std::cell::RefCell<EmitArea> = std::cell::RefCell::new(EmitArea::default());
}

/// The photon of a jump from the channels at the jump's time (spec §6). Owner: "光子、反冲". Precondition: `stream`
/// the jump's `Jump(j)` stream after its threshold; x the state at u*; some source with a positive weight.
/// Guarantee: the source (class, part) by its weight, the direction by its dipole pattern, the polarization by its
/// weight; Err where no source has a positive finite weight (the model's decay and its photons contradict). On this
/// thread's work area (`EmitArea`). Work: per channel its entries' `COMPLEX`, the draws' `ELEMENTARY`s.
pub(crate) fn emit(layout: &ChannelLayout, jumps: (&[C64], &[[C64; 3]]), phases: &[C64], classes: &[Class], lab: &[[C64; 3]; 3], x: &[C64], stream: &mut Stream) -> Result<(Photon, Work), String> {
    AREA.with(|area| emit_in(layout, jumps, phases, classes, lab, x, stream, &mut area.borrow_mut()))
}

/// `emit` on the work area `area`.
#[allow(clippy::too_many_arguments)]
fn emit_in(layout: &ChannelLayout, jumps: (&[C64], &[[C64; 3]]), phases: &[C64], classes: &[Class], lab: &[[C64; 3]; 3], x: &[C64], stream: &mut Stream, area: &mut EmitArea) -> Result<(Photon, Work), String> {
    let n = x.len();
    let (values, gradients) = jumps;
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let mut work = 0.0;
    let EmitArea { sources, amps, lab: ul, fields, du } = area;
    // Per source (class, part), in the channels' order, the amplitudes u_q per spherical axis and their weight: each
    // channel's u = Lx summed straight from the node's jump elements by its slot's phase times x_a
    // (`ChannelLayout::elements`; no channels gathered first -- LIMIT_F §53.3, the research's `emit_fused`).
    sources.clear();
    amps.clear();
    for o in 0..layout.count() {
        let (source, axis, list) = layout.elements(o);
        let k = match sources.iter().position(|s| s.0 == source) {
            Some(k) => k,
            None => {
                sources.push((source, 0.0));
                amps.resize(amps.len() + 3 * n, C64::ZERO);
                sources.len() - 1
            }
        };
        let u = &mut amps[(3 * k + axis) * n..(3 * k + axis + 1) * n];
        for &(j, slot, b, a) in list {
            u[b as usize] = u[b as usize].mul_add(phases[slot as usize] * x[a as usize], values[j as usize]);
        }
        work += 2.0 * COMPLEX * list.len() as f64;
    }
    // Source k's amplitude on axis q.
    let amp = |k: usize, q: usize| (3 * k + q) * n..(3 * k + q + 1) * n;
    for (k, o) in sources.iter_mut().enumerate() {
        o.1 = (0..3).map(|q| amps[amp(k, q)].iter().map(|c| c.norm_sqr()).sum::<f64>()).sum::<f64>() / norm;
    }
    let total: f64 = sources.iter().map(|o| o.1).sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err("一次跳变没有可发射的光子".into());
    }
    let mut pick = stream.uniform() * total;
    let mut chosen = sources.len() - 1;
    for (i, o) in sources.iter().enumerate() {
        if pick < o.1 {
            chosen = i;
            break;
        }
        pick -= o.1;
    }
    let (source, _) = sources[chosen];
    let (class, part, _) = source;
    let u: [&[C64]; 3] = std::array::from_fn(|q| &amps[amp(chosen, q)]);
    // The amplitudes on the lab axes: u_a = Σ_q W_aq·u_q (`Atom::lab_map`, the one map; the channels' axes are the
    // spherical components q = −1, 0, +1, 12 §5.5).
    ul.clear();
    for row in lab.iter() {
        ul.extend((0..n).map(|s| (0..3).fold(C64::ZERO, |acc, q| acc.mul_add(row[q], u[q][s]))));
    }
    let ul: [&[C64]; 3] = std::array::from_fn(|a| &ul[a * n..(a + 1) * n]);
    work += 9.0 * COMPLEX * n as f64;
    // The pattern: G_ab = ⟨u_a|u_b⟩ on the lab axes.
    let mut g = [[C64::ZERO; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            g[a][b] = inner(ul[a], ul[b]);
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
    fields.clear();
    for e in [&e1, &e2] {
        fields.extend((0..n).map(|s| ul[0][s].scale(e[0]) + ul[1][s].scale(e[1]) + ul[2][s].scale(e[2])));
    }
    let (f1, f2) = fields.split_at(n);
    let (w1, w2) = (f1.iter().map(|c| c.norm_sqr()).sum::<f64>(), f2.iter().map(|c| c.norm_sqr()).sum::<f64>());
    let f = if stream.uniform() * (w1 + w2) < w1 { (f1, w1) } else { (f2, w2) };
    work += 12.0 * n as f64 + 2.0 * ELEMENTARY + 3.0 * DIVISION;
    let scale = 1.0 / f.1.sqrt();
    let state: Vec<C64> = f.0.iter().map(|c| c.scale(scale)).collect();
    // The absorbed momentum: the class's conditional mean, bounded by one photon's; ∂_iL x on the chosen source's
    // channels only.
    let mut absorbed = [0.0; 3];
    let rate: f64 = u.iter().map(|ua| ua.iter().map(|c| c.norm_sqr()).sum::<f64>()).sum();
    du.clear();
    du.resize(3 * n, C64::ZERO);
    for o in 0..layout.count() {
        let (s, axis, list) = layout.elements(o);
        if s != source {
            continue;
        }
        du.fill(C64::ZERO);
        for &(j, slot, b, a) in list {
            let t = phases[slot as usize] * x[a as usize];
            let g = &gradients[j as usize];
            for i in 0..3 {
                du[i * n + b as usize] = du[i * n + b as usize].mul_add(t, g[i]);
            }
        }
        for i in 0..3 {
            absorbed[i] += inner(u[axis], &du[i * n..(i + 1) * n]).im;
        }
        work += 3.0 * COMPLEX * (list.len() + n) as f64;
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
