//! The solve's set-up before any trajectory (spec `18_solve.md` §2, `02_pipeline.md` steps 2–3): the atom, the scene,
//! the tweezer's full reference, the prepared wells of the initial components, the reported trap, the stability edge's
//! inputs and the physical prior of the step. These are the inputs the scout's ladder and the
//! initial ensemble read; each quantity is computed by its owner (`20_ownership.md` §1) and only assembled here.
//!
//! - **The prepared wells** (`15_stats.md` §1, `11_atom_scene.md` §4.3): per initial component g the trap light's
//!   potential W_g alone, its bottom by `Scene::trap`. The draw reads it through `motion_stats::Well`.
//! - **The reference state** of the reported trap is the request's chief initial component: the ground state of the
//!   largest initial population (the coordinator's decision of 2026-11-24, as the old engine's `solve::chief`).
//! - **The stability edge's ω_k²** (`14_step.md` §1): the kick's curvature comes from the trap light alone -- each
//!   ground state's prepared well against the reference well: W_g − W_ref = I(r)·(c_g − c_ref), c_g = W_g/I the state's
//!   shift per unit tweezer intensity. Its curvature is |c_g − c_ref|·∇∇I. For a paraxial Gaussian beam ‖∇∇I‖ is
//!   largest at the focus: I = e^{−2ρ²/(w²)}·w₀²/w², w = w₀√(1 + ζ²/z_R²); across the beam ∂²I/∂ρ² = −(4/w²)·I·(1 −
//!   4ρ²/w²) is at most 4I/w² ≤ 4/w₀² in modulus, largest at ρ = 0, ζ = 0; along it ∂²I/∂ζ² at ρ = 0 is
//!   −2/z_R²·(1 − 3s²)/(1 + s²)³, s = ζ/z_R, largest in modulus at s = 0 (monotone in s² there) -- so the focus holds
//!   the maximum of every second derivative, and of the Hessian's norm. Hence ω_k² = (ħ/m)·max_g|c_g − c_ref|·
//!   ‖∇∇I(0)‖₂, read at the structure point (the focus, at rest). The other light's and the explicit states' wells are
//!   not in it: the step check reads them (the pilot's τ/2τ, `18_solve.md` §3).
//! - **The physical prior** (`18_solve.md` §2; the old engine's `solve.rs` `prior`, `prior_step`,
//!   `pattern_wave_number`): T's step error, relative, goes as the square of the phase the light's pattern advances
//!   along an atom's path in a step, (k·v_T·τ)², and the step takes its share of T's allowance:
//!   k·v_T·τ = √(`STEP_SHARE`·δT/T), δT/T = √(`TEMPERATURE_TARGET`² + (T_sc/T)²) at the request's temperature T, T_sc
//!   the recoil part alone (`SUB_DOPPLER_RECOILS`·T_rec at one photon of the largest wave number of the beams of every
//!   frequency but the tweezer's; no zero point, the trap not yet known). k is the largest wave number of the pattern
//!   the trajectory model's Doppler frame leaves: a lone running wave's phase the frame takes away exactly, so only a
//!   beam that interferes with another beam of its own frequency counts (every beam of a standing wave, a lattice, six
//!   beams' cooling), at its own wave number. v_T = √(k_BT/m). No bound where no such beam is or the atoms have no
//!   speed; at most half the run (the request's last output).
use motion_core::larger;
use motion_atom::{Atom, Depths, Quadratic, Request, Scene, Trap, GROUND};
use motion_core::units::{hbar_over_mass, KT_PER_UK, STEP_SHARE, SUB_DOPPLER_RECOILS, TEMPERATURE_TARGET};
use motion_core::{eigh, Mat, Mat3, Vec3, Work, C64};
use motion_model::{Model, Tweezer};
use motion_stats::{Component, Envelope, EnvelopeBeam, Well};
use motion_step::Stability;
use std::sync::Arc;

/// One initial component's prepared well: the trap light's potential of its ground state alone (spec intro).
pub(crate) struct PreparedWell {
    scene: Arc<Scene>,
    depths: Depths,
    /// The ground state g (< GROUND).
    state: usize,
    /// Its bottom (µm), principal axes (rows) and frequencies along them (rad/µs).
    centre: Vec3,
    axes: Mat3,
    frequencies: Vec3,
    envelope: Envelope,
}

impl Well for PreparedWell {
    fn potential(&self, r: &Vec3) -> (f64, Vec3) {
        let (q, _) = self.scene.trap_potential(&self.depths, r);
        (q[self.state].value, q[self.state].gradient)
    }
    fn trap(&self) -> (Vec3, Mat3, Vec3) {
        (self.centre, self.axes, self.frequencies)
    }
    fn envelope(&self) -> Envelope {
        self.envelope.clone()
    }
}

/// Everything the solve reads before its first trajectory (spec intro).
pub(crate) struct Setup {
    pub request: Request,
    pub atom: Arc<Atom>,
    pub scene: Arc<Scene>,
    pub tweezer: Arc<Tweezer>,
    /// The initial motion's temperature (µK).
    pub temperature_uk: f64,
    pub depths: Depths,
    /// The initial components (ground state, weight), the weights the request's diagonal, Σ = 1.
    pub weights: Vec<(usize, f64)>,
    /// Per component its prepared well, in the order of `weights`.
    pub wells: Vec<PreparedWell>,
    /// The chief initial component's ground state: the reported trap's reference state.
    pub chief: usize,
    /// ħ/m (µm²/µs).
    pub hbar_over_mass: f64,
    /// Per ground state its shift per unit tweezer intensity c_g = W_g(0)/I(0) (rad/µs).
    pub shifts: [f64; GROUND],
}

impl Setup {
    /// The set-up of a request (spec intro). Precondition: none (the request is validated here first). Guarantee:
    /// refused with the owner's reason where the scene is not built or a prepared well does not hold the atom
    /// (`18_solve.md` §5). Work: the atom's, the scene's, the tweezer fold's and the trap searches', summed.
    pub fn of(request: &Request) -> Result<(Setup, Work), String> {
        let (atom, scene, tweezer, mut work) = light(request)?;
        let temperature_uk = request.temperature_uk.ok_or_else(|| "运动的准备需要初始温度：不动的原子不走这一步".to_string())?;
        let depths = tweezer.still();
        let weights = components(request);
        let chief = chief_of(&weights);

        // c_g at the focus, where the tweezer's intensity is its peak.
        let beam = &request.beams[request.trap_beam];
        let focus = [0.0; 3];
        let (amplitude, w) = beam.amplitude(&focus);
        work += w;
        let peak = amplitude.a.norm_sqr();
        let (at_focus, w) = scene.trap_potential(&depths, &focus);
        work += w;
        let mut shifts = [0.0; GROUND];
        for g in 0..GROUND {
            shifts[g] = at_focus[g].value / peak;
        }

        let mut wells = Vec::with_capacity(weights.len());
        for &(g, _) in &weights {
            let (trap, w) = prepared_trap(&scene, &depths, g)?;
            work += w;
            let (axes, curvatures) = principal(&trap.hessian)?;
            let h = hbar_over_mass(request.mass_kg);
            let frequencies = curvatures.map(|l| (h * l).sqrt());
            let envelope = Envelope { beams: vec![envelope_beam(beam)?], bound: -shifts[g] };
            wells.push(PreparedWell { scene: scene.clone(), depths, state: g, centre: trap.centre, axes, frequencies, envelope });
        }
        let hbar_over_mass = hbar_over_mass(request.mass_kg);
        Ok((Setup { request: request.clone(), atom, scene, tweezer, temperature_uk, depths, weights, wells, chief, hbar_over_mass, shifts }, work))
    }

    /// The request's initial diagonal (32 rows), the rows shown at t = 0.
    pub fn initial(&self) -> Vec<f64> {
        let d = &self.request.initial_density;
        (0..d.rows).map(|s| d[(s, s)].re).collect()
    }

    /// The initial components with their wells, for `motion_stats::draw_group`.
    pub fn components(&self) -> Vec<Component<'_>> {
        self.weights.iter().zip(&self.wells).map(|(&(state, weight), well)| Component { state, weight, well: well as &dyn Well }).collect()
    }

    /// The stability edge's inputs (spec intro; `14_step.md` §1): ω the prepared wells' largest frequency, ω_k² from
    /// the trap light's state dependence at the focus. Work: one `Beam::amplitude` and a 3 × 3 `eigh`.
    pub fn stability(&self) -> Result<(Stability, Work), String> {
        let omega = self.wells.iter().flat_map(|w| w.frequencies).fold(0.0, larger);
        let beam = &self.request.beams[self.request.trap_beam];
        let (a, mut work) = beam.amplitude(&[0.0; 3]);
        // ∇∇I = 2 Re(∇a*·∇aᵀ + a*·∇∇a).
        let mut hessian = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                hessian[i][j] = 2.0 * (a.gradient[i].conj() * a.gradient[j] + a.a.conj() * a.hessian[i][j]).re;
            }
        }
        let (_, curvatures) = principal(&hessian)?;
        work += Work(54.0);
        let norm = curvatures.iter().fold(0.0_f64, |m, c| larger(m, c.abs()));
        let reference = self.shifts[self.chief];
        let spread = self.shifts.iter().fold(0.0_f64, |m, c| larger(m, (c - reference).abs()));
        Ok((Stability { omega, kick_curvature: self.hbar_over_mass * spread * norm }, work))
    }

    /// The physical prior's step (µs) (spec intro). Work: none counted (set-up, a few per pair of beams).
    pub fn prior(&self) -> f64 {
        let beams = &self.request.beams;
        let trap = self.request.trap_beam;
        let others = || beams.iter().enumerate().filter(|&(l, _)| l != trap).map(|(_, b)| b);
        // The pattern's k: a non-tweezer beam with a partner of its own frequency; the recoil's: any non-tweezer beam.
        let pattern = others()
            .filter(|a| others().filter(|b| b.frequency_index == a.frequency_index).count() > 1)
            .map(|a| a.wave_number)
            .fold(0.0_f64, larger);
        let recoil = others().map(|b| b.wave_number).fold(0.0_f64, larger);
        let temperature = self.temperature_uk;
        let t_sc = SUB_DOPPLER_RECOILS * self.hbar_over_mass * recoil * recoil / KT_PER_UK;
        let allowance = if temperature > 0.0 { TEMPERATURE_TARGET.hypot(t_sc / temperature) } else { f64::INFINITY };
        let thermal = (KT_PER_UK * temperature * self.hbar_over_mass).sqrt();
        let half_run = 0.5 * self.request.times_us.last().copied().unwrap_or(0.0);
        prior_step(pattern, thermal, allowance).min(half_run)
    }

    /// The reported trap (`11_atom_scene.md` §4.2–§4.3): the reference state's trap-light potential plus the other
    /// light's smooth light shift (`Model::running_potential`) on `model`, its bottom by `Scene::trap`. Guarantee: the
    /// owner's refusal where it holds no atom. Work: the search's.
    pub fn reported(&self, model: &Model) -> Result<(Trap, Work), String> {
        let g = self.chief;
        let mut populations = [0.0; GROUND];
        populations[g] = 1.0;
        let failure = std::sync::Mutex::new(None::<String>);
        let v = |r: &Vec3| -> (Quadratic, Work) {
            let (q, mut w) = self.scene.trap_potential(&self.depths, r);
            let mut total = q[g];
            match model.running_potential(r, &populations) {
                Ok((extra, w2)) => {
                    w += w2;
                    total.value += extra.value;
                    for i in 0..3 {
                        total.gradient[i] += extra.gradient[i];
                        for j in 0..3 {
                            total.hessian[i][j] += extra.hessian[i][j];
                        }
                    }
                }
                Err(e) => {
                    failure.lock().unwrap().get_or_insert(e);
                }
            }
            (total, w)
        };
        let found = self.scene.trap(&v);
        if let Some(e) = failure.into_inner().unwrap() {
            return Err(e);
        }
        found
    }
}

/// The prepared well's trap of the ground state `g` (spec intro): the trap light's potential of `g` alone, its bottom by
/// `Scene::trap`. Guarantee: the owner's refusal where it holds no atom. Work: the search's.
fn prepared_trap(scene: &Scene, depths: &Depths, g: usize) -> Result<(Trap, Work), String> {
    scene.trap(&|r: &Vec3| {
        let (q, w) = scene.trap_potential(depths, r);
        (q[g], w)
    })
}

/// The tweezer's trap of a request, before any solve (the page's live trap frequencies, ui-design.md §6.21): the
/// prepared well of its reference state -- the chief initial component, the reported trap's -- as `Setup::of` prepares
/// it, the trap light alone. The reported trap adds the other light's smooth shift on G, whose build takes 0.1–0.5 s
/// (the app's examples, measured 2026-12-09); this needs the scene alone, 15–70 ms. Guarantee: refused with the
/// owner's reason where the request is not built or the well holds no atom. Work: the scene's and the search's.
pub fn tweezer_trap(request: &Request) -> Result<(Trap, Work), String> {
    let (_, scene, tweezer, mut work) = light(request)?;
    let (trap, w) = prepared_trap(&scene, &tweezer.still(), chief_of(&components(request)))?;
    work += w;
    Ok((trap, work))
}

/// The reference state of the reported trap: the ground state of the largest initial population (spec intro).
fn chief_of(weights: &[(usize, f64)]) -> usize {
    weights.iter().copied().fold((weights[0].0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a }).0
}

/// The atom in the request's light, whether it moves or is held (spec intro): the request validated, its atom, its
/// scene and the tweezer's fold. Guarantee: refused with the owner's reason. Work: theirs, summed.
pub(crate) fn light(request: &Request) -> Result<(Arc<Atom>, Arc<Scene>, Arc<Tweezer>, Work), String> {
    request.validate()?;
    let (atom, mut work) = Atom::of(request)?;
    let atom = Arc::new(atom);
    let (scene, w) = Scene::of(request, &atom)?;
    work += w;
    let scene = Arc::new(scene);
    let (tweezer, w) = Tweezer::of(scene.clone(), atom.clone())?;
    work += w;
    Ok((atom, scene, Arc::new(tweezer), work))
}

/// The initial components: the ground states of nonzero initial population with it as the weight, in the basis order.
pub(crate) fn components(request: &Request) -> Vec<(usize, f64)> {
    (0..GROUND).map(|g| (g, request.initial_density[(g, g)].re)).filter(|&(_, w)| w > 0.0).collect()
}

/// The prior's step (µs) at the pattern's wave number k (rad/µm), the thermal speed v_T (µm/µs) and T's relative
/// allowance δT/T: √(STEP_SHARE·δT/T)/(k·v_T); infinite where k·v_T = 0.
pub(crate) fn prior_step(k: f64, thermal: f64, allowance: f64) -> f64 {
    let rate = k * thermal;
    if rate > 0.0 {
        (STEP_SHARE * allowance).sqrt() / rate
    } else {
        f64::INFINITY
    }
}

/// The principal axes (unit eigenvectors as rows) and curvatures of a symmetric 3 × 3 matrix.
fn principal(h: &Mat3) -> Result<(Mat3, Vec3), String> {
    let mut m = Mat::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            m[(i, j)] = C64::real(h[i][j]);
        }
    }
    let (e, _) = eigh(&m).map_err(|e| format!("3 × 3 本征分解没有收敛（{} 次迭代）", e.iterations))?;
    let mut axes = [[0.0; 3]; 3];
    for k in 0..3 {
        for i in 0..3 {
            axes[k][i] = e.vectors[(i, k)].re;
        }
    }
    Ok((axes, [e.values[0], e.values[1], e.values[2]]))
}

/// The tweezer's frame and sizes for the envelope (`motion_stats::EnvelopeBeam`): rows two unit vectors across the
/// beam, then its direction; focus at the origin; z_R = k·w₀²/2.
fn envelope_beam(beam: &motion_atom::Beam) -> Result<EnvelopeBeam, String> {
    let waist = beam.waist.ok_or_else(|| "光镊需要束腰".to_string())?;
    let n = unit(beam.direction);
    let least = (0..3).min_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs())).unwrap();
    let mut axis = [0.0; 3];
    axis[least] = 1.0;
    let e1 = unit(cross(&n, &axis));
    let e2 = cross(&n, &e1);
    Ok(EnvelopeBeam { frame: [e1, e2, n], focus: [0.0; 3], waist, rayleigh: 0.5 * beam.wave_number * waist * waist })
}

fn norm(v: &Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn unit(v: Vec3) -> Vec3 {
    let n = norm(&v);
    v.map(|x| x / n)
}

fn cross(a: &Vec3, b: &Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[cfg(test)]
mod tests;
