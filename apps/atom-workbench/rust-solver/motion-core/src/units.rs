//! Constants and unit conversions (spec `10_core.md` §1; owner of "常数、目标、份额" and "γ_k 舍入",
//! `20_ownership.md` §1). The only numbers of the solver that no request gives; each is one of the kinds
//! `01_principles.md` §3.5 allows, its source beside it.
//!
//! Units of the whole solver (spec README): length µm, time µs, energy and frequency rad/µs (an energy E as E/ħ),
//! momentum as the wave number κ = p/ħ (1/µm), temperature µK, field V/m, wave number rad/µm. A velocity in µm/µs is
//! the same number in m/s.

use std::f64::consts::{FRAC_1_SQRT_2, TAU};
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
/// The step kernel's work elasticity e_k = −d ln K/d ln b: the share of the kernel's work saved per e-fold of its
/// tolerance b. Source: measured, LIMIT_S_stepmerge §144 (b from 1e-4 to 1e-2: S2 0.033, tilt0 0.032, PGC3D 0.029,
/// tilt2 0.017; 1e-8 to 1e-4: 0.013–0.027). The work grows as ln(1/b), so one number holds near the optimum.
pub const KERNEL_ELASTICITY: f64 = 0.03;
/// The kernel's share a/ε of a target when the model error already takes `model`·ε of it (FINAL §2.10; LIMIT_S
/// §142.2 with A added linearly). Source: derived -- the ledger E² = (A_m + a)² + c² + S², the work
/// W ∝ S⁻²·c^(−1/p)·b^(−e_k); its least at fixed E gives c² = S²/(2p) and a·(A_m + a) = e_k·S²/2, so with
/// x = A_m + a and κ = e_k·p/(2p + 1): (1 + κ)x² − A_m·x − κ = 0.
pub const fn kernel_share(model: f64) -> f64 {
    let kappa = KERNEL_ELASTICITY * ORDER as f64 / (1.0 + 2.0 * ORDER as f64);
    let x = (model + square_root(model * model + 4.0 * kappa * (1.0 + kappa))) / (2.0 * (1.0 + kappa));
    x - model
}
/// The step kernel's tolerance b (relative, per µs of the step: the kernel books max(est, b)·length into the
/// trajectory's deviation, `motion-step` step.rs). Source: derived (FINAL §2.10) -- the tightest of the looks' kernel
/// shares at their own scales: the rows with their model error at the booking cap ε/√2 (the most the ledger takes; b
/// is fixed before the model error is read) and t·|dO/dt| ≈ 1, POPULATION_TARGET·`kernel_share`(1/√2) = 4.1e-4; the
/// loss and the relative looks (T, push, velocity) carry no model error, 0.05·0.109 and 0.1·0.109.
pub const KERNEL_TOLERANCE: f64 = {
    let rows = POPULATION_TARGET * kernel_share(FRAC_1_SQRT_2);
    let loss = POPULATION_TARGET * kernel_share(0.0);
    let relative = TEMPERATURE_TARGET * kernel_share(0.0);
    let least = if rows < loss { rows } else { loss };
    if least < relative {
        least
    } else {
        relative
    }
};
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
/// The paths the selection starts with (`17_select.md` §5). Source: the contract's definition.
pub const WALKS: usize = 4;
/// The interval of the intermediate results. Source: the contract (the app's wait for a message times out at 120 s).
pub const CHECKPOINT: Duration = Duration::from_secs(60);
/// The random streams' seed (`random::Stream`). Source: the contract -- one request is reproduced bit for bit, so the
/// seed is fixed (a request carries no seed).
pub const SEED: u64 = 0;
/// The ratio of successive changes past which the exact fold maps again (`16_refold_paths.md` §3). Source: the plan,
/// PLAN l.362–365 -- at 0.4 the next map's error q/(1 − q) reaches two thirds of the last change [prototype
/// s:refold.rs l.715–717].
pub const MAP_AGAIN: f64 = 0.4;
/// Anderson's window from the second map on (`16_refold_paths.md` §3). Source: the plan, PLAN l.362–365: Anderson(5)
/// [prototype s:refold.rs l.719–720].
pub const ANDERSON: usize = 5;
/// The whole Anderson windows without a new least change past which an iteration has stopped converging
/// (`16_refold_paths.md` §3): 4·(`ANDERSON` + 1) steps (Walker–Ni's window restarts). Source: the prototype
/// [s:refold.rs l.859–879]; its derivation open (`21_open.md`).
pub const STALLED_WINDOWS: usize = 4;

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
