//! The scene: the Hamiltonian by terms (spec `11_atom_scene.md` §4). Owner (`20_ownership.md` §1) of "H(r, t) 的
//! 各项" (`Scene`), "阱光的势 V" (`Scene::trap_potential`), "丢失能量" (`Scene::loss_energy`); the trap centre and
//! frequencies are in `scene/trap.rs`.
//!
//! H(r, t) = H0 − Σ_ω O_ω(E_ω(0)) + Σ_ω O_ω(E_ω(r)) + Σ_l [a_l(r)·X_l·e^{−i f_l t} + h.c.]
//!           + [a_tw(r)*·R_tw·e^{−i f̄ t} + h.c.]
//!
//! - f_l = ω_l − w_l, the beam's frequency in the atom's rest frame: ω_l = frequency_index·Φ, w_l the Doppler shift.
//! - The tweezer carries its counter-rotating coupling R_tw at f̄ = −(ω_tw + 2ν) + w_tw, ν the carrier (the last
//!   frequency axis).
//! - The outside forms' whole focus value O(0) is taken out of H0: the request's H0 is the spectrum of "bare atom plus
//!   Zeeman plus focus outside forms" in its eigenbasis, so with every light off H is the bare atom.
//! - Frequencies are carried exactly as integer vectors, one component per generator (one per beam, and the carrier
//!   ν). A beat is a difference of these vectors; one exactly zero is zero.
//!
//! `Scene` is the one place that assembles H; any module that needs a term of H asks it.
//!
//! **The trap light's potential** (§4.2): per ground state g, W_g(r) = I_tw(r)·(depth_g + Re O_tw(E_tw)_gg), I_tw =
//! |a_tw|², depth_g the tweezer fold's light shift at unit intensity (`12_structure_fold.md` §5.3 `Tweezer::still`,
//! passed in as `Depths`), O_tw the tweezer's own outside form; ∇I = 2Re(a*∇a), ∇∇I = 2Re(∇a*∇aᵀ + a*∇∇a). A mixed
//! state's V = Σ_g p_g W_g. The reported trap adds the other light's smooth light shift (`running_potential`) on top.
//!
//! **The loss** (§4.3): E = (ħ/m)κ²/2 + V_loss(r) above the escape value, V_loss the population-weighted trap-light
//! potential (the tweezer's conservative potential alone), the escape value its value far away; independent of the
//! trap region. `Scene::loss_energy` is the loss energy's one implementation; its readers are the trajectory's loss
//! (motion-step `trajectory.rs`, at every step's end and after every jump; `step.rs`, the jump inside a step) and the
//! fold's escape momentum κ_esc (motion-model `fold.rs` `Draft::of`).

mod frame;
mod trap;

pub use frame::Floquet;
pub use trap::Trap;

use crate::atom::Atom;
use crate::field::{Field, Light};
use crate::request::{frequency_of, Level, OutsideForm, Request, GROUND, STATES};
use motion_core::units::hbar_over_mass;
use motion_core::{Mat, Mat3, Vec3, Work, COMPLEX, C64};
use std::f64::consts::TAU;

/// The tweezer fold's light shift of every ground state at unit intensity (rad/µs), `Tweezer::still`
/// (`12_structure_fold.md` §5.3). The scene's potentials need it, and motion-atom cannot depend on
/// motion-model, so the caller passes it in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Depths(pub [f64; GROUND]);

/// A potential's second-order expansion at a point (spec §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Quadratic {
    /// V (rad/µs).
    pub value: f64,
    /// ∇V (rad/µs/µm) on the lab axes.
    pub gradient: Vec3,
    /// ∇∇V (rad/µs/µm²), row-major, symmetric.
    pub hessian: Mat3,
}

/// The loss energy and its escape value (spec §4.3): the atom is lost when `energy` > `escape`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loss {
    /// E = (ħ/m)κ²/2 + V_loss(r) (rad/µs).
    pub energy: f64,
    /// V_loss far away (rad/µs).
    pub escape: f64,
}

/// One coupling term of H: a beam's co- or counter-rotating coupling with its exact frequency vector.
#[derive(Clone, Debug)]
pub struct Coupling {
    /// The beam (an index into the request's beams).
    pub beam: usize,
    /// Whether this is the counter-rotating term (the tweezer's R_tw) rather than the co-rotating X_l.
    pub counter: bool,
    /// The coupling at the focus (rad/µs, 32 × 32 row-major, excited ← ground).
    pub matrix: Mat,
    /// Its frequency's integer vector, one component per generator (`Scene::generators`): the beam's own and the
    /// carrier's.
    pub frequency: Vec<i32>,
}


/// The scene: every term of H(r, t) (spec §4.1).
#[derive(Clone, Debug)]
pub struct Scene {
    /// H0 − Σ_ω O_ω(E_ω(0)) (rad/µs, 32 × 32).
    bare: Mat,
    /// Every coupling term, co-rotating per beam, then the tweezer's counter-rotating one.
    couplings: Vec<Coupling>,
    /// One outside form per distinct frequency, as the request gives it.
    outside_forms: Vec<OutsideForm>,
    /// The generators' frequencies at rest (rad/µs), one per beam, then the carrier ν.
    generators: Vec<f64>,
    /// Per generator its wave vector (rad/µm) (zero for the carrier).
    wave_vectors: Vec<Vec3>,
    light: Light,
    hbar_over_mass: f64,
    /// The tweezer's own outside form's shift of every ground state at its unit intensity, Re O_tw(E_tw)_gg (rad/µs).
    own: [f64; GROUND],
    /// The request's frequency axes (rad/µs, the carrier last) and every beam's integer index on them: what the frame
    /// reads (`Floquet::choose`).
    pub(crate) axes: Vec<f64>,
    pub(crate) indices: Vec<Vec<i32>>,
    /// The request's H0 diagonal (rad/µs), the emission's decay Σ_a C_a†C_a's diagonal (1/µs) and the levels.
    pub(crate) h0: Vec<f64>,
    pub(crate) widths: Vec<f64>,
    pub(crate) levels: Vec<Level>,
}

/// B(E, E′) = Σ_pq E_p*·E′_q·A_pq of an outside form's nine matrices (A_qq = O_q; for the pair p < q, A_pq =
/// (X − iY)/2, A_qp = (X + iY)/2, X, Y its Re and Im matrices): B(E, E) = O(E) (`OutsideForm`). Work: 9 × 32² × 4
/// `COMPLEX` and the 12 field products.
pub(crate) fn bilinear(m: &[Mat; 9], e: &[C64; 3], f: &[C64; 3]) -> (Mat, Work) {
    let mut out = Mat { rows: STATES, cols: STATES, data: vec![C64::ZERO; STATES * STATES] };
    let mut work = Work(12.0 * COMPLEX);
    for q in 0..3 {
        work += out.add_scaled(e[q].conj() * f[q], &m[q]);
    }
    for (i, (p, q)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        let (x, y) = (&m[3 + 2 * i], &m[4 + 2 * i]);
        let (pq, qp) = (e[p].conj() * f[q] * 0.5, e[q].conj() * f[p] * 0.5);
        work += out.add_scaled(pq + qp, x);
        work += out.add_scaled((qp - pq) * C64::I, y);
    }
    (out, work)
}

/// The tweezer's own frequency axis (`Scene::of`, `Floquet::choose`): an axis on which the tweezer's index is nonzero and
/// every other generator's zero -- every other beam's, and the carrier's, whose index is the unit on the last axis, so
/// the last axis is never the tweezer's own. It tells the tweezer's beats with the other light in the frame's lattice
/// (n_tw). A lone tweezer at index zero (the app's reference laser) has none, and needs none.
pub(crate) fn tweezer_axis(scene: &Scene) -> Option<usize> {
    let tw = scene.light.trap_beam;
    let index = &scene.indices[tw];
    let carrier = scene.axes.len().checked_sub(1)?;
    (0..carrier).find(|&i| index[i] != 0 && scene.indices.iter().enumerate().all(|(l, b)| l == tw || b[i] == 0))
}

impl Scene {
    /// The scene of a validated request and its atom (spec §4.1). Owner: "H(r, t) 的各项". Precondition:
    /// `request.validate()` holds. Guarantee: the frequencies exact integer vectors (each beam's co-rotating coupling at
    /// its own generator e_l, the tweezer's counter-rotating one at −e_tw − 2e_ν); with every light off H is the bare
    /// atom (the outside forms' whole focus value O_ω(E_ω(0)) taken out of H0). Refused: a tweezer beside other light
    /// without a frequency axis of its own (`tweezer_axis`: the frame tells its beats by it). Work: the outside forms'
    /// focus values, counted.
    pub fn of(request: &Request, atom: &Atom) -> Result<(Scene, Work), String> {
        let beams = &request.beams;
        let tw = request.trap_beam;
        let axes: Vec<f64> = request.frequencies_mhz.iter().map(|f| TAU * f).collect();
        let carrier = axes.len() - 1;
        let generators: Vec<f64> = beams.iter().map(|b| frequency_of(&axes, &b.frequency_index)).chain(std::iter::once(axes[carrier])).collect();
        let count = generators.len();
        let unit = |g: usize| -> Vec<i32> { (0..count).map(|h| (h == g) as i32).collect() };
        let mut couplings: Vec<Coupling> = beams.iter().enumerate().map(|(l, b)| Coupling { beam: l, counter: false, matrix: b.coupling.clone(), frequency: unit(l) }).collect();
        couplings.push(Coupling {
            beam: tw,
            counter: true,
            matrix: beams[tw].counter_coupling.clone(),
            frequency: (0..count).map(|h| -((h == tw) as i32) - 2 * ((h == count - 1) as i32)).collect(),
        });
        let mut work = Work(0.0);
        let mut bare = request.hamiltonian.clone();
        let field = Field::of(request);
        for (omega, form) in request.outside_forms.iter().enumerate() {
            let e: [C64; 3] = std::array::from_fn(|q| field.frequency(omega).1.iter().fold(C64::ZERO, |s, &l| s + beams[l].field[q]));
            let (o, w) = bilinear(&form.matrices, &e, &e);
            work += w + bare.add_scaled(C64::real(-1.0), &o);
        }
        let own_form = request.outside_forms.iter().find(|f| f.frequency_index == beams[tw].frequency_index).expect("validated: one form per frequency");
        let (own, w) = bilinear(&own_form.matrices, &beams[tw].field, &beams[tw].field);
        work += w;
        let decay: Vec<f64> = (0..STATES).map(|s| (0..3).map(|a| (0..STATES).map(|g| request.emission[a][(g, s)].norm_sqr()).sum::<f64>()).sum()).collect();
        let scene = Scene {
            bare,
            couplings,
            outside_forms: request.outside_forms.clone(),
            wave_vectors: beams.iter().map(|b| b.wave_vector()).chain(std::iter::once([0.0; 3])).collect(),
            generators,
            light: Light { field, trap_beam: tw },
            hbar_over_mass: hbar_over_mass(request.mass_kg),
            own: std::array::from_fn(|g| own[(g, g)].re),
            axes,
            indices: beams.iter().map(|b| b.frequency_index.clone()).collect(),
            h0: (0..STATES).map(|s| request.hamiltonian[(s, s)].re).collect(),
            widths: decay,
            levels: atom.states.clone(),
        };
        if tweezer_axis(&scene).is_none() && beams.len() > 1 {
            return Err(format!("光镊 {} 需要一条与其他光分开的频率轴（它与那些光的拍频靠这条轴区分）", beams[tw].id));
        }
        Ok((scene, work))
    }
    /// H0 − Σ_ω O_ω(E_ω(0)) (rad/µs, 32 × 32).
    pub fn bare(&self) -> &Mat {
        &self.bare
    }
    /// The coupling terms of H.
    pub fn couplings(&self) -> &[Coupling] {
        &self.couplings
    }
    /// The outside forms, one per distinct frequency of the beams, as the request gives them: the 9 fixed matrices O_i
    /// of each (the zero tier judges on them, `12_structure_fold.md` §2).
    pub fn outside_forms(&self) -> &[OutsideForm] {
        &self.outside_forms
    }
    /// Σ_ω O_ω(E_ω(r)) and its gradient on the lab axes (rad/µs, rad/µs/µm; 32 × 32 each): O(E) = B(E, E), ∂_i O =
    /// B(∂_i E, E) + B(E, ∂_i E). Work: per frequency `Field::at` + 9 × 32² `COMPLEX` and three times that for the
    /// gradient.
    pub fn outside(&self, r: &Vec3) -> (Mat, [Mat; 3], Work) {
        let zero = || Mat { rows: STATES, cols: STATES, data: vec![C64::ZERO; STATES * STATES] };
        let (mut value, mut gradient) = (zero(), [zero(), zero(), zero()]);
        let mut work = Work(0.0);
        for (omega, form) in self.outside_forms.iter().enumerate() {
            let (e, w) = self.light.field.at(omega, r);
            work += w;
            let (o, w) = bilinear(&form.matrices, &e.e, &e.e);
            work += w + value.add_scaled(C64::ONE, &o);
            for i in 0..3 {
                let (a, w1) = bilinear(&form.matrices, &e.gradient[i], &e.e);
                let (b, w2) = bilinear(&form.matrices, &e.e, &e.gradient[i]);
                work += w1 + w2 + gradient[i].add_scaled(C64::ONE, &a) + gradient[i].add_scaled(C64::ONE, &b);
            }
        }
        (value, gradient, work)
    }
    /// The number of frequency generators: one per beam and the carrier.
    pub fn generators(&self) -> usize {
        self.generators.len()
    }
    /// The rest-frame frequency (rad/µs) of an integer frequency vector, Σ_g c_g ω_g. Guarantee: exactly zero for the
    /// zero vector (only nonzero coefficients are summed). Work: one multiply-add per generator.
    pub fn frequency(&self, coordinates: &[i32]) -> f64 {
        coordinates.iter().zip(&self.generators).filter(|(&c, _)| c != 0).map(|(&c, &w)| f64::from(c) * w).sum()
    }
    /// The Doppler shift Σ_g c_g w_g at the wave number κ, w_g = ħ(k_g·κ + |k_g|²/2)/m (rad/µs)
    /// (`12_structure_fold.md` §5.2): the change of the atom's kinetic energy as it absorbs a photon of generator g (the
    /// carrier has none). Work: 5 per nonzero generator.
    pub fn doppler(&self, coordinates: &[i32], kappa: &Vec3) -> f64 {
        coordinates
            .iter()
            .zip(&self.wave_vectors)
            .filter(|(&c, _)| c != 0)
            .map(|(&c, k)| {
                let dot = k[0] * kappa[0] + k[1] * kappa[1] + k[2] * kappa[2];
                let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                f64::from(c) * self.hbar_over_mass * (dot + 0.5 * k2)
            })
            .sum()
    }
    /// The request's frequency axes (rad/µs, the carrier last), on which every beam's frequency is an integer vector.
    pub fn frequency_axes(&self) -> &[f64] {
        &self.axes
    }
    /// The light (fields and tweezer).
    pub fn light(&self) -> &Light {
        &self.light
    }
    /// ħ/m (µm²/µs).
    pub fn hbar_over_mass(&self) -> f64 {
        self.hbar_over_mass
    }
    /// The trap light's potential W_g(r) of every ground state, its gradient and Hessian (spec §4.2): I_tw(r)·(depth_g +
    /// Re O_tw(E_tw)_gg), ∇I = 2Re(a*∇a), ∇∇I = 2Re(∇a*∇aᵀ + a*∇∇a). Owner: "阱光的势 V". Precondition: `depths` is
    /// the tweezer fold's `Tweezer::still`. Guarantee: the conservative potential of the trap light alone. Work:
    /// `Beam::amplitude` for the tweezer, its outside form's 9 × 8 terms, 30 per state.
    pub fn trap_potential(&self, depths: &Depths, r: &Vec3) -> ([Quadratic; GROUND], Work) {
        let (a, work) = self.light.field.beams()[self.light.trap_beam].amplitude(r);
        let intensity = a.a.norm_sqr();
        let slope: Vec3 = std::array::from_fn(|i| 2.0 * (a.a.conj() * a.gradient[i]).re);
        let curvature: Mat3 = std::array::from_fn(|i| std::array::from_fn(|j| 2.0 * (a.gradient[i].conj() * a.gradient[j] + a.a.conj() * a.hessian[i][j]).re));
        let wells = std::array::from_fn(|g| {
            let d = depths.0[g] + self.own[g];
            Quadratic { value: intensity * d, gradient: slope.map(|x| x * d), hessian: curvature.map(|row| row.map(|x| x * d)) }
        });
        (wells, work + Work(9.0 * GROUND as f64 + 12.0 * COMPLEX + 30.0 * GROUND as f64))
    }
    /// The loss energy at (r, κ) for the ground populations p_g (spec §4.3): E = (ħ/m)κ²/2 + Σ_g p_g W_g(r), the escape
    /// value V_loss far away, where the tweezer's intensity vanishes: 0. Owner: "丢失能量"; judgement "轨迹丢失" reads
    /// it. Precondition: Σ p_g = 1 to round-off. Guarantee: the one implementation; `energy > escape` is the loss;
    /// independent of the trap region. Work: `trap_potential`'s + 2·GROUND + 6.
    pub fn loss_energy(&self, depths: &Depths, r: &Vec3, kappa: &Vec3, populations: &[f64; GROUND]) -> (Loss, Work) {
        let (wells, work) = self.trap_potential(depths, r);
        let potential: f64 = wells.iter().zip(populations).map(|(w, p)| p * w.value).sum();
        let kinetic = 0.5 * self.hbar_over_mass * (kappa[0] * kappa[0] + kappa[1] * kappa[1] + kappa[2] * kappa[2]);
        (Loss { energy: kinetic + potential, escape: 0.0 }, work + Work(2.0 * GROUND as f64 + 6.0))
    }
}

#[cfg(test)]
mod tests;
