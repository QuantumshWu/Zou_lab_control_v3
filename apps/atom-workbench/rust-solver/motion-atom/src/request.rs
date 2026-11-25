//! The request of the external contract (spec `11_atom_scene.md` §1; owner of "请求、校验、拒绝消息",
//! `20_ownership.md` §1). Contract: `..\contract.md` §1 (the request) and §2.4 (errors and refusals),
//! `docs/PLUGIN_PROTOCOL.md`, and the TypeScript side's `src/full-master-model.ts` `MotionModel`.
//!
//! `Request::from_native` is the one mapping from the native JSONL request to these types: every layer refuses
//! unknown fields and requires each of its fields. `Request::validate` holds the checks of the request itself. The
//! refusals are written in English as the contract writes them today; the app translates them word for word
//! (`src/solver-words.ts`). JSON is read by `serde_json` with float_roundtrip: a number is the exact double
//! JSON.stringify wrote.
//!
//! The model basis holds the 8 ground states first (`GROUND`); H0 is diagonal in it.

use motion_core::{Mat, Vec3, C64};
use serde_json::Value;

/// The internal states: the 32 Rb87 states of the model basis.
pub const STATES: usize = 32;
/// The ground states (5S₁/₂, F = 1 and 2), the first `GROUND` of the basis.
pub const GROUND: usize = 8;

/// A state's manifold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Manifold {
    Ground,
    D1,
    D2,
}

/// A state's label `manifold-F-m` read (src/physics.ts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub manifold: Manifold,
    pub f: u8,
    pub m: i8,
}

/// One laser beam. Beams of one frequency are one coherent field, each with its own spatial phase.
#[derive(Clone, Debug, PartialEq)]
pub struct Beam {
    /// The beam's id in the scene.
    pub id: String,
    /// The laser's name as the scene shows it.
    pub name: String,
    /// The direction of propagation n on the lab axes x, y, z (read as a direction only).
    pub direction: Vec3,
    /// |k| = 2πν/c (rad/µm).
    pub wave_number: f64,
    /// A Gaussian beam focused at the origin: its waist w₀, the 1/e² intensity radius at the focus (µm). None: a
    /// plane wave.
    pub waist: Option<f64>,
    /// The beam's frequency as exact integer coordinates on `Request::frequencies_mhz`: equal frequencies are equal
    /// bit for bit.
    pub frequency_index: Vec<i32>,
    /// X, the co-rotating excited ← ground coupling at the focus (rad/µs, 32 × 32 row-major, rows excited).
    pub coupling: Mat,
    /// R, the counter-rotating coupling at the focus (rad/µs, 32 × 32, excited ← ground).
    pub counter_coupling: Mat,
    /// E_q, the beam's field at the focus (V/m) on the spherical components q = −1, 0, +1, in that order.
    pub field: [C64; 3],
}

/// The outside shift of the beams of one frequency as a form in their summed field E (rad/µs/(V/m)²):
/// O(E) = Σ_i x_i(E) O_i, x = (|E_q|² for q = −1, 0, +1, then per pair p < q Re(E_p*E_q), Im(E_p*E_q)).
#[derive(Clone, Debug, PartialEq)]
pub struct OutsideForm {
    pub frequency_index: Vec<i32>,
    /// The 9 Hermitian 32 × 32 matrices O_i in the order of x.
    pub matrices: [Mat; 9],
    /// The transitions to the levels outside the model.
    pub transitions: Vec<Transition>,
}

/// One transition of a model manifold to a level outside the model, its mixing and shift forms per model state
/// (each in the coordinates x of `OutsideForm`: m_s(E) = Σ_i x_i mixing[i][s] (1/(V/m)²), o_s(E) = Σ_i x_i
/// shift[i][s] (rad/µs/(V/m)²)).
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub name: String,
    pub mixing: [Vec<f64>; 9],
    pub shift: [Vec<f64>; 9],
}

/// A motion solve's request: the model, the initial state and the output times.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// The model basis: 32 labels `manifold-F-m`, ground first.
    pub states: Vec<String>,
    /// H0 (rad/µs, 32 × 32) in the states' own frames: the bare atom, the Zeeman shift and the outside forms' focus
    /// value, in its eigenbasis; diagonal in the model basis.
    pub hamiltonian: Mat,
    /// Each state's frame frequency (MHz): 0 for ground states, ν_frame for excited ones.
    pub frame_frequencies_mhz: Vec<f64>,
    /// The frequency axes (MHz) the beams' `frequency_index` counts on; the last is the carrier ν.
    pub frequencies_mhz: Vec<f64>,
    pub beams: Vec<Beam>,
    /// One outside form per distinct frequency of the beams.
    pub outside_forms: Vec<OutsideForm>,
    /// The tweezer: an index into `beams`.
    pub trap_beam: usize,
    /// [C_x, C_y, C_z] (1/√µs, 32 × 32, ground ← excited): Σ_a D[C_a] is the spontaneous emission.
    pub emission: [Mat; 3],
    pub mass_kg: f64,
    /// The initial motion's temperature (µK).
    pub temperature_uk: f64,
    /// The initial internal density (32 × 32), diagonal in the model basis.
    pub initial_density: Mat,
    /// The output times (µs): from 0, evenly spaced.
    pub times_us: Vec<f64>,
}

impl Level {
    /// The label `manifold-F-m` read, or why it is not one. Work: none counted (parsing).
    pub fn parse(label: &str) -> Result<Level, String> {
        todo!()
    }
    /// Whether the state is a ground state.
    pub fn is_ground(&self) -> bool {
        todo!()
    }
}

impl Request {
    /// The native JSONL request mapped to the types (spec §1): the one mapping. Owner: "请求". Precondition: none.
    /// Guarantee: every layer refuses unknown fields; every field present; the shapes without which no request is
    /// built checked; ends with `validate`. Refusals in English as the contract writes them. Work: none counted.
    pub fn from_native(json: &Value) -> Result<Request, String> {
        todo!()
    }

    /// The request's own checks (spec §1; judgement "请求合不合格", `20_ownership.md` §2): the trap beam a Gaussian
    /// beam focused at the origin and the one beam of its frequency (no reflected tweezer); every beam paraxial with a
    /// constant polarization vector; the other light on D1/D2 alone; the initial state a legal density matrix; at most
    /// `MOST_SAMPLES` times and at most `LONGEST_TIME_US`. These are what makes the node tables' single axis s hold by
    /// construction (`13_node.md` §2.2). Guarantee: Ok exactly when all hold, else the contract's reason. Work: none
    /// counted.
    pub fn validate(&self) -> Result<(), String> {
        todo!()
    }

    /// The 32 labels read as `Level`s, in the basis order. Work: none counted.
    pub fn levels(&self) -> Result<Vec<Level>, String> {
        todo!()
    }
}
