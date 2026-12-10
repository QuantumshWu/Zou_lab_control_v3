//! Constants and unit conversions (spec `10_core.md` §1; owner of "常数、目标、份额" and "γ_k 舍入",
//! `20_ownership.md` §1). The only numbers of the solver that no request gives; each is one of the kinds
//! `01_principles.md` §3.5 allows, its source beside it.
//!
//! Units of the whole solver (spec README): length µm, time µs, energy and frequency rad/µs (an energy E as E/ħ),
//! momentum as the wave number κ = p/ħ (1/µm), temperature µK, field V/m, wave number rad/µm. A velocity in µm/µs is
//! the same number in m/s.

use std::f64::consts::TAU;
use std::time::Duration;

// ---------------------------------------------------------------------------------------------------------------------
// The user's targets, the scheme, the statistics.

/// The population and loss target, absolute. Source: the user's target (`01_principles.md` §2).
pub const POPULATION_TARGET: f64 = 0.05;
/// The total temperature's target, relative; the push's and the mean velocity's too. Source: the user's target.
pub const TEMPERATURE_TARGET: f64 = 0.10;
/// The scheme's order p. Source: the format's order, the splitting A(τ/2)·B(τ)·A(τ/2) (`14_step.md`).
pub const ORDER: i32 = 2;
/// The confidence z. Source: the user's confidence (`01_principles.md` §2).
pub const CONFIDENCE: f64 = 2.0;
/// The step error's share of a target, √(1/(1 + 2·ORDER)) = √(1/5) at p = 2. Source: derived -- with the total work
/// W ∝ S⁻²τ⁻¹ and the bias b ∝ τ^p at a fixed E² = b² + S², W is least at b/E = √(1/(1 + 2p)).
pub const STEP_SHARE: f64 = square_root(1.0 / (1.0 + 2.0 * ORDER as f64));
/// The step kernel's tolerance b: the relative accuracy (dimensionless) the kernel holds each piece's integrals to; the
/// step books max(est, b) times the piece's length (µs) into the trajectory's deviation X (`motion-step` step.rs), which
/// the rows, T, the push and the velocity carry as strict bounds (`looks::Strict`). Source, in two steps (FINAL §2.10):
/// the number was derived first, from a·(A_m + a) = e_k·S²/2 at the share e_k = 0.03 of the statistics left to the
/// kernel; it was then kept as a constant on a measurement, not on that formula: on the same trajectories against
/// b = 1e-8 the loss shows no change -- tilt0 +0.0007 ± 0.0022 at 1000 µs (8448 pairs), tilt2 −0.0014 ± 0.0056 (1408),
/// S2 5 ms and PGC3D 1 ms every one of 1406 and 1408 fates the same -- and 4.1e-4 is 12 % faster a step than 1e-8 on
/// tilt2, the same on PGC3D. Any smaller value passes the same test; a larger one was not measured. Scope: those four
/// scenes and durations. **The loss's booking of it is not a bound**: the loss, a count of threshold events, has no
/// clean reading of the kernel's error -- its X̄·|dL/dt| term bounds a stretch of time, not a moved count, and the τ/2τ
/// pair does not read an error that is b per µs at every τ --, so on another scene the loss's kernel error is
/// unbooked; the result's notes say so (`motion-solve` result.rs `notes`).
pub const KERNEL_TOLERANCE: f64 = 4.1e-4;
/// The semiclassical floor in recoil temperatures: 30 k_BT_rec (`01_principles.md` §2, T_sc). Source: the user's
/// semiclassical lower bound.
pub const SUB_DOPPLER_RECOILS: f64 = 30.0;
/// The classical region's boundary reported per output, k_BT ≥ CLASSICAL·ħω; decides nothing. Source: the contract's
/// definition (the result's `classical`).
pub const CLASSICAL: f64 = 4.0;
/// The trap region: outside it every beam of the trap light is below this share of its focus value. Used by the trap
/// centre's descent alone (`11_atom_scene.md` §4.3). Source: the contract's definition.
pub const REGION_INTENSITY: f64 = 1.0 / 20.0;

// ---------------------------------------------------------------------------------------------------------------------
// The contract's caps and definitions.

/// The most trajectories a solve runs. Source: the contract's cap (2¹⁴, named in its reason text).
pub const MOST_TRAJECTORIES: u64 = 1 << 14;
/// The most constant steps of one trajectory. Source: the contract's cap (2²⁴).
pub const MOST_STEPS: u64 = 1 << 24;
/// The longest run a request asks for (µs), 10 s. Source: the contract.
pub const LONGEST_TIME_US: f64 = 1e7;
/// The most output times of a request. Source: the contract.
pub const MOST_SAMPLES: usize = 2000;
/// The wavelengths (µm) light other than the tweezer may have: the band of the D1 (795 nm) and D2 (780 nm) lines,
/// 765–810 nm. Source: the contract's legal input range for the allowed approximation that the other light couples the
/// 32 states on D1/D2 alone (the user, 2026-11-19). An input range, not a model tolerance.
pub const D_LINES_UM: (f64, f64) = (0.765, 0.810);
/// The trajectories of one Latin-hypercube group (`15_stats.md` §1). Source: the contract's definition.
pub const GROUP: usize = 8;
/// The interval of the intermediate results. Source: the contract (the app's wait for a message times out at 120 s).
pub const CHECKPOINT: Duration = Duration::from_secs(60);
/// The interval at which a working solve says so where it has sent nothing else (`alive.rs`). Source: the contract's
/// 120 s wait, of which this is an eighth: a message lost or late by several intervals is still in time.
pub const ALIVE: Duration = Duration::from_secs(15);
/// The random streams' seed (`random::Stream`). Source: the contract -- one request is reproduced bit for bit, so the
/// seed is fixed (a request carries no seed).
pub const SEED: u64 = 0;

// ---------------------------------------------------------------------------------------------------------------------
// Physical constants (SI 2019: h, k_B and c exact) and the solver's conversions.

/// Planck's constant h (J s).
pub const PLANCK: f64 = 6.626_070_15e-34;
/// ħ = h/2π (J s).
pub const HBAR: f64 = PLANCK / TAU;
/// Boltzmann's constant k_B (J/K).
pub const BOLTZMANN: f64 = 1.380_649e-23;
/// The speed of light c (m/s, the same number in µm/µs).
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;
/// k_B/ħ in rad/µs per µK: T as the rate k_BT/ħ = KT_PER_UK·T ((J/K)/(J s) × 10⁻⁶ K/µK × 10⁻⁶ s/µs).
pub const KT_PER_UK: f64 = BOLTZMANN / HBAR * 1e-12;

/// ħ/m (µm²/µs) of a mass m (kg): (J s/kg = m²/s) × 10¹² µm²/m² × 10⁻⁶ s/µs. The kinetic energy (rad/µs) of κ is
/// (ħ/m)κ²/2, the velocity (µm/µs) (ħ/m)κ.
#[inline]
pub fn hbar_over_mass(mass_kg: f64) -> f64 {
    HBAR / mass_kg * 1e6
}

/// A trap's zero point ħω̄/2k_B (µK), ω̄ the mean of its frequencies (rad/µs): the quantum floor of T's target
/// (`temperature_floor`).
#[inline]
pub fn zero_point(frequencies: [f64; 3]) -> f64 {
    (frequencies[0] + frequencies[1] + frequencies[2]) / 3.0 / (2.0 * KT_PER_UK)
}

/// The semiclassical floor `SUB_DOPPLER_RECOILS`·T_rec (µK), k_B·T_rec = (ħk)²/m: k the atom's D2 photon's wave number
/// (rad/µm, motion-atom `Atom::recoil_wave_number`), ħ/m (µm²/µs). The atom's number, not a run's reading: T changes
/// only where the light scatters, and where it scatters T is not held below it. Readers: `temperature_floor` and the
/// drop's price of T (motion-model `TemperatureScale::floor`), which needs no trap: T_sc ≥ it whatever the trap.
#[inline]
pub fn sub_doppler(wave_number: f64, hbar_over_mass: f64) -> f64 {
    SUB_DOPPLER_RECOILS * hbar_over_mass * wave_number * wave_number / KT_PER_UK
}

/// T_sc = max(`sub_doppler`, `zero_point`) (µK; `01_principles.md` §2): the floor of T's target, one number a run,
/// the same for every look, every level and the drop's choice. Reader: the ledger's scales (motion-solve
/// `Scales::of`).
#[inline]
pub fn temperature_floor(wave_number: f64, frequencies: [f64; 3], hbar_over_mass: f64) -> f64 {
    sub_doppler(wave_number, hbar_over_mass).max(zero_point(frequencies))
}

/// The share-move bound on T (`15_stats.md` §2.3; its owner motion-stats `Estimate::moved`, whose implementation this
/// is, here so that the drop's choice in motion-model prices T with it too): a share w of the held atoms moved anywhere
/// in the bound set moves k_B·T by at most w·(a + max(‖x̄_P‖, min(a, ‖x̄_P‖ + 2aw)))², a = √(2K_max). Inputs: w;
/// K_max the bound set's largest kinetic energy (rad/µs); ‖x̄_P‖ the held mean's norm in the same units as a
/// (√(rad/µs)). Returns the bound in µK, one axis's. A share beyond 1 is 1; none at w = 0. Precondition: w ≥ 0.
/// Work: 12.
#[inline]
pub fn share_move(share: f64, kinetic_max: f64, mean_norm: f64) -> f64 {
    if share == 0.0 {
        return 0.0;
    }
    let w = share.min(1.0);
    let a = (2.0 * kinetic_max).sqrt();
    let far = mean_norm.max(a.min(mean_norm + 2.0 * a * w));
    w * (a + far) * (a + far) / KT_PER_UK
}

/// The held atoms' ceiling of the total T (µK): (2/3)·K_max/k_B, K_max the bound set's largest kinetic energy (rad/µs,
/// motion-model `TemperatureScale::kinetic`, the deepest ground state's depth at the focus). An atom is lost where its
/// energy (ħ/m)κ²/2 + V(r) passes the escape value (motion-atom `Scene::loss_energy`, a first passage at every step's
/// end and jump), V(r) no lower than the focus's, so a held atom's kinetic energy is at most K_max, and a window cut at
/// the loss keeps only the part it was held in; the total T, the axes' mean of (ħ/m)·(⟨κ_a²⟩ less the path), is then at
/// most (1/3)·(ħ/m)⟨κ²⟩ ≤ (2/3)·K_max. The exact T lies in [0, ceiling]. Infinite where K_max is. Reader: motion-solve
/// `Scales` (T's range, `looks::settled`). Work: 2.
#[inline]
pub fn held_ceiling(kinetic_max: f64) -> f64 {
    2.0 * kinetic_max / (3.0 * KT_PER_UK)
}

// ---------------------------------------------------------------------------------------------------------------------
// The floating-point format.

/// The unit round-off u of f64, 2⁻⁵³.
pub const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// Higham's γ_k = k·u/(1 − k·u): the relative rounding bound of k successive operations (Accuracy and Stability of
/// Numerical Algorithms, §3.1).
#[inline]
pub fn rounding(k: usize) -> f64 {
    let ku = k as f64 * UNIT_ROUNDOFF;
    ku / (1.0 - ku)
}

/// √a for a ≥ 0 in a constant (f64::sqrt is not const): Heron's iteration from max(a, 1), monotone down to √a, stopped
/// where a step no longer decreases it.
const fn square_root(a: f64) -> f64 {
    let mut x = if a > 1.0 { a } else { 1.0 };
    loop {
        let next = 0.5 * (x + a / x);
        if !(next < x) {
            return x;
        }
        x = next;
    }
}

#[cfg(test)]
mod tests;
