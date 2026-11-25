//! The initial ensemble (spec `15_stats.md` §1; owner of "初态", `20_ownership.md` §1).
//!
//! - Every initial component sits in its own prepared well: the trap light alone, its centre found by
//!   `Scene::trap` (`11_atom_scene.md` §4.3). motion-stats depends on motion-core alone, so the caller hands the
//!   wells in (`Well`).
//! - **The distribution**: the lowered isothermal (King) distribution f(r, κ) ∝ (e^{−E/k_BT} − 1)₊ times each axis's
//!   harmonic Wigner factor; E = (ħ/m)κ²/2 + V(r), V relative to its far value, T the request's temperature.
//! - **The draw**: exact rejection sampling under a proven envelope, the random numbers from the `Initial` stream.
//! - **The groups**: `GROUP` = 8 trajectories a group, a Latin hypercube within the group, the groups independent.
//! - **The temperature windows' cumulants**: per trajectory and lab axis, from t = 0, the integrals of 1, κ and κ²
//!   and the moments of κ in the time's powers about a set of origins. A window's value is the difference of its two
//!   ends' cumulants.
//! - t = 0 shows this ensemble's kinetic temperature (the UI and the documentation each say so in one sentence).

use motion_core::{Vec3, Work};

/// A prepared well as the draw sees it (skeleton-added: the wells come from motion-atom, which this crate does not
/// depend on).
pub trait Well: Sync {
    /// V(r) relative to its far value (rad/µs), negative inside the well.
    fn potential(&self, r: &Vec3) -> f64;
    /// The well's centre (µm).
    fn centre(&self) -> Vec3;
    /// Its frequencies on the lab axes (rad/µs), for the Wigner factors and the envelope.
    fn frequencies(&self) -> Vec3;
}

/// One initial component: a ground state with its weight and its prepared well.
pub struct Component<'a> {
    /// The ground state (an index into the model basis, < GROUND).
    pub state: usize,
    /// Its initial population (the request's diagonal), Σ = 1.
    pub weight: f64,
    pub well: &'a dyn Well,
}

/// A trajectory's initial state (the "态类型" motion-step reads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    /// The trajectory's number: group·GROUP + its place in the group.
    pub trajectory: u64,
    /// Its initial ground state.
    pub state: usize,
    /// Position (µm).
    pub r: Vec3,
    /// Wave number κ = p/ħ (1/µm).
    pub kappa: Vec3,
}

/// One axis's cumulants from t = 0 (spec §1).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct AxisSums {
    /// ∫1 dt (µs).
    pub one: f64,
    /// ∫κ dt (µs/µm).
    pub kappa: f64,
    /// ∫κ² dt (µs/µm²).
    pub kappa2: f64,
    /// ∫κ·(t − o)^j dt per origin o and power j, row-major `[origin][power]`, powers 0..=degree.
    pub moments: Vec<f64>,
}

/// A trajectory's temperature-window cumulants on the three lab axes (spec §1).
#[derive(Clone, Debug, PartialEq)]
pub struct Cumulants {
    /// The time they are summed to (µs).
    pub t: f64,
    /// The origins of the time powers (µs).
    pub origins: Vec<f64>,
    /// The highest power.
    pub degree: usize,
    pub axes: [AxisSums; 3],
}

/// The GROUP trajectories of group `group` (spec §1). Owner: "初态". Precondition: weights Σ = 1; T > 0. Guarantee:
/// exact draws of the King distribution times the Wigner factors, a Latin hypercube within the group; a pure function
/// of (seed, group) through the `Initial` streams (`01_principles.md` §3.8). Work: per draw the envelope's and the
/// rejections' counted operations.
pub fn draw_group(
    seed: u64,
    group: u64,
    components: &[Component<'_>],
    temperature_uk: f64,
    hbar_over_mass: f64,
) -> (Vec<Start>, Work) {
    todo!()
}

impl Cumulants {
    /// Zero cumulants at t = 0 for the given origins and degree. Work: none counted.
    pub fn new(origins: Vec<f64>, degree: usize) -> Cumulants {
        todo!()
    }
    /// Adds a stretch of the path on a quadrature: the times, their weights (µs) and κ there. Precondition: the
    /// times after `self.t`. Guarantee: exact for the rule's degree. Work: per node 3·(3 + origins·(degree + 1))
    /// multiply-adds.
    pub fn add(&mut self, times: &[f64], weights: &[f64], kappa: &[Vec3]) -> Work {
        todo!()
    }
}
