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
//! trap region. `Scene::loss_energy` is the loss energy's one implementation; the selection's loss conversion bins
//! energies with it (`17_select.md` §2.2).

mod trap;

pub use trap::Trap;

use crate::atom::Atom;
use crate::field::Light;
use crate::request::{OutsideForm, Request, GROUND};
use motion_core::{Mat, Mat3, Vec3, Work};

/// The tweezer fold's light shift of every ground state at unit intensity (rad/µs), `Tweezer::still`
/// (`12_structure_fold.md` §5.3). Skeleton-added: the scene's potentials need it, and motion-atom cannot depend on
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

/// The floquet frame (spec `12_structure_fold.md` §4), chosen by `Floquet::choose` as `motion/src/floquet/frame.rs`
/// builds it (the frame's choice: the strong couplings static, α from pairs of the strong ones on one ground level, β per level from its
/// strongest coupling, a Raman pair's second order where it is the stronger, each state then settled on the lattice point
/// nearest its energy along φ). Everything in it is exact integers: the model reads an element b ← a on a component of
/// key c as fast by n = n_c − n_b + n_a (`Floquet::fast`), and its beat from the frame vectors.
///
/// The coordinates are the scene's generators (`Scene::generators`: one per beam, then the carrier ν) and, last, the
/// frame's own rate α where the frame has one (`Floquet::alpha`); a coupling's frequency vector (`Coupling::frequency`)
/// reads as one over these coordinates with a zero α component.
#[derive(Clone, Debug, PartialEq)]
pub struct Floquet {
    /// θ_s for every model state (`STATES` of them, the basis order): one integer component per coordinate.
    pub states: Vec<Vec<i32>>,
    /// Per coordinate (each generator, then α if present) its fast coordinates (n_φ, n_tw): n_φ the ground hyperfine
    /// φ's count, n_tw the tweezer's photons. Exact integers.
    pub coordinates: Vec<[i32; 2]>,
    /// Per coordinate its rest-frame value (rad/µs): the generators' `Scene::frequency` of their unit vectors, then α.
    pub values: Vec<f64>,
    /// Whether the last coordinate is the frame's rate α (a frame with fewer than two strong couplings on one ground
    /// level has none).
    pub alpha: bool,
}

impl Floquet {
    /// The frame of the scene at rest (spec `12_structure_fold.md` §4), the algorithm of `motion/src/floquet/frame.rs`
    /// `Frame::new` with the coordinates above: the couplings of the beams other than the tweezer ranked by their
    /// first-order amplitude |V|/|E_e − E_g − f − iΓ_e/2|, α from pairs of the strong ones on one ground level, β per
    /// level from its strongest coupling (a Raman pair's second order where that is the stronger), then every state
    /// settled on the lattice point nearest its energy along φ. Owner: the frame vectors and the fast coordinates.
    /// Precondition: `energies` the static energy of every model state (`STATES`, rad/µs, the basis order) of the
    /// reference the frame is chosen on -- the 32 states with the tweezer folded (motion-model's `Tweezer`), given by
    /// the caller since motion-atom does not fold. Guarantee: every component an exact integer; any choice is an exact
    /// change of variables, the choice only keeps the strong couplings static. Work: none counted (made once, integer
    /// and ranking bookkeeping).
    pub fn choose(scene: &Scene, energies: &[f64]) -> Floquet {
        todo!()
    }
    /// The fast part (n_φ, n_tw) of an integer vector over the coordinates, Σ_g c_g·coordinates_g; a vector shorter than
    /// the coordinates (a coupling's, without α) is read with zeros beyond its end. Guarantee: exact (integer sums).
    /// Work: none counted (integer bookkeeping).
    pub fn fast(&self, vector: &[i32]) -> [i32; 2] {
        todo!()
    }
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
}

impl Scene {
    /// The scene of a validated request and its atom (spec §4.1). Owner: "H(r, t) 的各项". Precondition:
    /// `request.validate()` holds. Guarantee: the frequencies exact integer vectors; with every light off H is the
    /// bare atom. Work: the outside forms' focus values, counted.
    pub fn of(request: &Request, atom: &Atom) -> Result<(Scene, Work), String> {
        todo!()
    }
    /// H0 − Σ_ω O_ω(E_ω(0)) (rad/µs, 32 × 32).
    pub fn bare(&self) -> &Mat {
        todo!()
    }
    /// The coupling terms of H.
    pub fn couplings(&self) -> &[Coupling] {
        todo!()
    }
    /// Σ_ω O_ω(E_ω(r)) and its gradient on the lab axes (rad/µs, rad/µs/µm; 32 × 32 each). Work: per frequency
    /// `Field::at` + 9 × 32² `COMPLEX` and three times that for the gradient.
    pub fn outside(&self, r: &Vec3) -> (Mat, [Mat; 3], Work) {
        todo!()
    }
    /// The outside forms, one per distinct frequency of the beams, as the request gives them: the 9 fixed matrices O_i
    /// of each (the zero tier judges on them, `12_structure_fold.md` §2).
    pub fn outside_forms(&self) -> &[OutsideForm] {
        todo!()
    }
    /// The number of frequency generators: one per beam and the carrier.
    pub fn generators(&self) -> usize {
        todo!()
    }
    /// The rest-frame frequency (rad/µs) of an integer frequency vector, Σ_g c_g ω_g. Guarantee: exactly zero for the
    /// zero vector. Work: one multiply-add per generator.
    pub fn frequency(&self, coordinates: &[i32]) -> f64 {
        todo!()
    }
    /// The Doppler shift Σ_g c_g w_g at the wave number κ, w_g = ħ(k_g·κ + |k_g|²/2)/m (rad/µs)
    /// (`12_structure_fold.md` §5.2). Work: 5 per nonzero generator.
    pub fn doppler(&self, coordinates: &[i32], kappa: &Vec3) -> f64 {
        todo!()
    }
    /// The light (fields and tweezer).
    pub fn light(&self) -> &Light {
        todo!()
    }
    /// ħ/m (µm²/µs).
    pub fn hbar_over_mass(&self) -> f64 {
        todo!()
    }
    /// The trap light's potential W_g(r) of every ground state, its gradient and Hessian (spec §4.2). Owner: "阱光的
    /// 势 V". Precondition: `depths` is the tweezer fold's `Tweezer::still`. Guarantee: the conservative potential of
    /// the trap light alone. Work: `Beam::amplitude` for the tweezer, its outside form's 9 × 8 terms, 30 per state.
    pub fn trap_potential(&self, depths: &Depths, r: &Vec3) -> ([Quadratic; GROUND], Work) {
        todo!()
    }
    /// The loss energy at (r, κ) for the ground populations p_g (spec §4.3). Owner: "丢失能量"; judgement "轨迹丢失"
    /// reads it. Precondition: Σ p_g = 1 to round-off. Guarantee: the one implementation; `energy > escape` is the loss.
    /// Work: `trap_potential`'s + 2·GROUND + 6.
    pub fn loss_energy(&self, depths: &Depths, r: &Vec3, kappa: &Vec3, populations: &[f64; GROUND]) -> (Loss, Work) {
        todo!()
    }
}
