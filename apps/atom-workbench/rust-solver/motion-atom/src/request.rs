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

use motion_core::units::{rounding, LONGEST_TIME_US, MOST_SAMPLES};
use motion_core::{Mat, Vec3, C64};
use serde_json::{Map, Value};

/// The internal states: the 32 Rb87 states of the model basis.
pub const STATES: usize = 32;
/// The ground states (5S₁/₂, F = 1 and 2), the first `GROUND` of the basis.
pub const GROUND: usize = 8;

use motion_core::units::D_LINES_UM;

/// Why a motion block along an axis or in a plane is refused (contract §2.4; shown in the app).
pub(crate) const ONLY_3D: &str = "运动只按三维计算（半经典）：不计算沿单个轴或在平面内的运动";
/// Why a tweezer without a waist is refused (contract §2.4; shown in the app).
pub(crate) const NO_WAIST: &str = "光镊需要束腰（按功率与束腰或按数值孔径给出的聚焦光束）：原子在聚焦于它的光镊里";
/// Why an initial state with population in an excited state is refused (shown in the app): each initial component
/// sits in its own prepared well, and no prepared well describes an excited state's motion.
pub(crate) const ON_GROUND: &str = "运动计算的初态需在基态上：初态在激发态上有布居";
/// Why a request of a moving atom with the mean is refused (translated by the app).
pub(crate) const TRAJECTORY_ALONE: &str = "A motion request is a trajectory alone: meanOnly and includeMean are false";
/// Why a scene without a tweezer is refused, moving or held (shown in the app).
pub(crate) const NEEDS_TRAP: &str = "需要光镊：场景里没有打开的光镊";
/// Why the atom's description is refused.
pub(crate) const ATOM: &str = "The motion block needs a positive temperature and mass";
/// Why a block with one of the motion's two fields alone is refused.
pub(crate) const MOVING_OR_HELD: &str = "The motion block names the axis and the temperature together (a moving atom) or neither (an atom held at the focus)";
/// The times T (µs) of the long-time mean p̄(T) a mean run returns: 100 ms and 1 s (contract §1.2; the app's
/// `MEAN_HORIZONS_US`, src/types.ts).
pub const MEAN_HORIZONS_US: [f64; 2] = [1e5, 1e6];
/// Why a model is not the full one.
pub(crate) const FULL_MODEL: &str = "rb87-full/2 requires the complete 32-state Rb87 model";
/// The initial density in the messages of its matrix's checks.
const INITIAL_DENSITY: &str = "The initial density";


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

/// A solve's request: the model, the initial state, the output times and the long-time means asked.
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
    /// The initial motion's temperature (µK). None: the atom does not move -- it is held at the focus (r = 0, κ = 0,
    /// no recoil: the motion's special case, `18_solve.md` §8).
    pub temperature_uk: Option<f64>,
    /// The initial internal density (32 × 32), diagonal in the model basis.
    pub initial_density: Mat,
    /// The output times (µs): from 0, evenly spaced; none of a request for the means alone.
    pub times_us: Vec<f64>,
    /// The times T (µs) of the long-time means p̄(T) asked, ascending; none of a trajectory alone. Of a held atom
    /// only.
    pub mean_horizons_us: Vec<f64>,
    /// The quantities the solver controls (`Control`).
    pub control: Control,
}

/// The quantities of a moving atom a request has the solver control (`options.control`, `18_solve.md` §4): bring
/// within their targets by the step level and the number of trajectories. A quantity not controlled is estimated all
/// the same and comes with its whole account -- model, step, statistics, read on the runs the controlled ones paid
/// for --, larger where those runs do not hold it. Three names, the kinds of quantity under a target: the populations
/// are the 32 rows together -- no reader asks for some rows (a scan shows every F group, which is every row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Control {
    /// The total temperature.
    pub temperature: bool,
    /// The loss.
    pub loss: bool,
    /// The 32 states' populations.
    pub populations: bool,
}

impl Control {
    /// Every quantity under a target: a request that names none (`options.control` absent).
    pub const ALL: Control = Control { temperature: true, loss: true, populations: true };
    /// `options.control` read: a list of `"temperature"`, `"loss"`, `"populations"`, each at most once (none: nothing is
    /// controlled, the run is the least the solver makes).
    fn parse(v: &Value) -> Result<Control, String> {
        let mut control = Control { temperature: false, loss: false, populations: false };
        for name in array(v, "options.control")? {
            let named = match name.as_str() {
                Some("temperature") => &mut control.temperature,
                Some("loss") => &mut control.loss,
                Some("populations") => &mut control.populations,
                _ => return Err(invalid(CONTROL_NAMES)),
            };
            if std::mem::replace(named, true) {
                return Err(invalid(CONTROL_NAMES));
            }
        }
        Ok(control)
    }
}

const CONTROL_NAMES: &str = "options.control lists \"temperature\", \"loss\" and \"populations\", each at most once";

impl Level {
    /// The label `manifold-F-m` read (manifold ground, D1 or D2), or why it is not one. Work: none counted (parsing).
    pub fn parse(label: &str) -> Result<Level, String> {
        let mut parts = label.splitn(3, '-');
        let manifold = match parts.next() {
            Some("ground") => Some(Manifold::Ground),
            Some("D1") => Some(Manifold::D1),
            Some("D2") => Some(Manifold::D2),
            _ => None,
        };
        match (manifold, parts.next().and_then(|f| f.parse().ok()), parts.next().and_then(|m| m.parse().ok())) {
            (Some(manifold), Some(f), Some(m)) => Ok(Level { manifold, f, m }),
            _ => Err(format!("The state label {label} is not manifold-F-m")),
        }
    }
    /// Whether the state is a ground state.
    pub fn is_ground(&self) -> bool {
        self.manifold == Manifold::Ground
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Reading the native line's JSON: types, presence, unknown fields.

/// The motion block's fields, a beam's, an outside form's, a transition's and a field component's (contract §1.4):
/// each of these objects refuses any other field.
const MOTION_FIELDS: [&str; 10] =
    ["axis", "trapBeamId", "temperatureUK", "massKg", "fieldVectorG", "hamiltonian", "frameFrequenciesMHz", "beams", "outsideForms", "emission"];
const BEAM_FIELDS: [&str; 11] = [
    "id",
    "name",
    "direction",
    "waveNumberPerUm",
    "waistUm",
    "intensityMWcm2",
    "frequencyIndex",
    "coupling",
    "counterCoupling",
    "outsideShift",
    "electricField",
];
const FORM_FIELDS: [&str; 3] = ["frequencyIndex", "matrices", "transitions"];
const TRANSITION_FIELDS: [&str; 3] = ["name", "mixing", "shift"];
const AMPLITUDE_FIELDS: [&str; 2] = ["re", "im"];

fn invalid(why: impl std::fmt::Display) -> String {
    format!("Invalid request: {why}")
}
/// A JSON object; with `known`, one of those fields alone.
fn object<'a>(v: &'a Value, what: &str, known: Option<&[&str]>) -> Result<&'a Map<String, Value>, String> {
    let o = v.as_object().ok_or_else(|| invalid(format!("{what} must be an object")))?;
    if let Some(k) = known.and_then(|known| o.keys().find(|k| !known.contains(&k.as_str()))) {
        return Err(invalid(format!("unknown field `{k}` in {what}")));
    }
    Ok(o)
}
/// A field that must be present; null counts as absent.
fn get<'a>(o: &'a Map<String, Value>, key: &str, what: &str) -> Result<&'a Value, String> {
    o.get(key).filter(|v| !v.is_null()).ok_or_else(|| invalid(format!("missing field `{key}` in {what}")))
}
fn number(v: &Value, what: &str) -> Result<f64, String> {
    v.as_f64().ok_or_else(|| invalid(format!("{what} must be a number")))
}
fn array<'a>(v: &'a Value, what: &str) -> Result<&'a Vec<Value>, String> {
    v.as_array().ok_or_else(|| invalid(format!("{what} must be an array")))
}
fn numbers(v: &Value, what: &str) -> Result<Vec<f64>, String> {
    array(v, what)?.iter().map(|x| number(x, what)).collect()
}
fn triple(v: &Value, what: &str) -> Result<Vec3, String> {
    numbers(v, what)?.try_into().map_err(|_| invalid(format!("{what} must have three entries")))
}
fn text<'a>(v: &'a Value, what: &str) -> Result<&'a str, String> {
    v.as_str().ok_or_else(|| invalid(format!("{what} must be a string")))
}
fn integers(v: &Value, what: &str) -> Result<Vec<i32>, String> {
    array(v, what)?
        .iter()
        .map(|x| x.as_i64().and_then(|i| i32::try_from(i).ok()).ok_or_else(|| invalid(format!("{what} must hold integers"))))
        .collect()
}
fn count(v: &Value, what: &str) -> Result<usize, String> {
    v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| invalid(format!("{what} must be a nonnegative integer")))
}
/// A 32 × 32 matrix from its real and imaginary parts, each a row-major array of 32 × 32 numbers.
fn matrix(re: &Value, im: &Value, what: &str) -> Result<Mat, String> {
    let (re, im) = (numbers(re, what)?, numbers(im, what)?);
    if re.len() != STATES * STATES || im.len() != STATES * STATES {
        return Err(format!("{what} must be a 32 x 32 row-major matrix"));
    }
    Ok(Mat { rows: STATES, cols: STATES, data: re.iter().zip(&im).map(|(&a, &b)| C64::new(a, b)).collect() })
}
/// An operator: the matrix of an object's `real` and `imag` (nothing else of the object is read).
fn operator(v: &Value, what: &str) -> Result<Mat, String> {
    let o = object(v, what, None)?;
    matrix(get(o, "real", what)?, get(o, "imag", what)?, what)
}

impl Request {
    /// The native JSONL request mapped to the types (spec §1): the one mapping. Owner: "请求". The line is
    /// `{options, model: {dimension, states, initialReal, initialImag, frequencyCoordinates, motion, …}, …}` (contract
    /// §1.1–§1.4). The motion block's `axis` and `temperatureUK` are given together (the atom moves in 3D from that
    /// temperature) or not at all (the atom is held at the focus: `temperature_uk` None). The options: of a moving
    /// atom a trajectory alone (`includeMean` and `meanOnly` false; `includeMean` absent is true, as the native
    /// protocol reads it); of a held atom the trajectory, with the long-time means at `MEAN_HORIZONS_US` where
    /// `includeMean`, or those means alone where `meanOnly` (no output times); `durationUs` in
    /// (0, `LONGEST_TIME_US`], `samples` in [2, `MOST_SAMPLES`]; a request from before 2026-12-04 may name a `device`,
    /// "gpu" or "cpu", read and dropped (every solve runs on the CPU); `control` the quantities the solver controls
    /// (`Control`), absent every one. The times are linspace(0, durationUs, samples),
    /// t_i = durationUs·i/(samples − 1). Every other field of the motion block is required, those the solver does not read
    /// (the magnetic field, a beam's intensity and its own outside shift: H0, the couplings and the outside forms hold
    /// them) for their presence alone. Precondition: none. Guarantee: every layer of the motion block refuses unknown
    /// fields; every field present; the shapes without which no request is built checked; ends with `validate`.
    /// Refusals in English as the contract writes them. Work: none counted.
    pub fn from_native(json: &Value) -> Result<Request, String> {
        let line = object(json, "the request", None)?;
        let empty = Map::new();
        let options = match line.get("options") {
            Some(v) => object(v, "options", None)?,
            None => &empty,
        };
        let flag = |key: &str, absent: bool| match options.get(key) {
            None => Ok(absent),
            Some(v) => v.as_bool().ok_or_else(|| invalid(format!("options.{key} must be a boolean"))),
        };
        let (mean_only, with_mean) = (flag("meanOnly", false)?, flag("includeMean", true)?);
        if let Some(device) = options.get("device") {
            if !matches!(device.as_str(), Some("gpu") | Some("cpu")) {
                return Err(invalid("options.device must be \"gpu\" or \"cpu\""));
            }
        }
        let control = options.get("control").map_or(Ok(Control::ALL), Control::parse)?;
        let duration = number(get(options, "durationUs", "options")?, "options.durationUs")?;
        if !(duration.is_finite() && duration > 0.0) {
            return Err("The trajectory duration must be a positive finite time".into());
        }
        if duration > LONGEST_TIME_US {
            return Err(format!("The trajectory duration is limited to {} s (requested {} s)", LONGEST_TIME_US / 1e6, duration / 1e6));
        }
        let samples = count(get(options, "samples", "options")?, "options.samples")?;
        if !(2..=MOST_SAMPLES).contains(&samples) {
            return Err(format!("A trajectory has 2 to {MOST_SAMPLES} samples (requested {samples})"));
        }
        let model = object(get(line, "model", "the request")?, "the model", None)?;
        let states: Vec<String> = match model.get("states") {
            Some(v) => array(v, "model.states")?.iter().map(|s| text(s, "model.states").map(str::to_owned)).collect::<Result<_, _>>()?,
            None => vec![],
        };
        if count(get(model, "dimension", "the model")?, "model.dimension")? != STATES {
            return Err(FULL_MODEL.into());
        }
        let frequencies_mhz = match model.get("frequencyCoordinates").filter(|v| !v.is_null()) {
            Some(c) => match object(c, "model.frequencyCoordinates", None)?.get("frequenciesMHz").filter(|v| !v.is_null()) {
                Some(f) => numbers(f, "model.frequencyCoordinates.frequenciesMHz")?,
                None => vec![],
            },
            None => vec![],
        };
        let motion = object(get(model, "motion", "the model")?, "the motion block", Some(&MOTION_FIELDS))?;
        let field = |key: &str| get(motion, key, "the motion block");
        // A moving atom names its motion's axis and temperature; an atom held at the focus neither.
        let present = |key: &str| motion.get(key).is_some_and(|v| !v.is_null());
        let temperature_uk = match (present("axis"), present("temperatureUK")) {
            (true, true) => {
                if text(field("axis")?, "motion.axis")? != "3d" {
                    return Err(ONLY_3D.into());
                }
                Some(number(field("temperatureUK")?, "motion.temperatureUK")?)
            }
            (false, false) => None,
            _ => return Err(MOVING_OR_HELD.into()),
        };
        if temperature_uk.is_some() && (mean_only || with_mean) {
            return Err(TRAJECTORY_ALONE.into());
        }
        let mass_kg = number(field("massKg")?, "motion.massKg")?;
        // The contract's field that the solver does not read (H0 holds the magnetic field): present, no more.
        field("fieldVectorG")?;
        let frame_frequencies_mhz = numbers(field("frameFrequenciesMHz")?, "motion.frameFrequenciesMHz")?;
        let beams = array(field("beams")?, "motion.beams")?.iter().map(beam).collect::<Result<Vec<Beam>, String>>()?;
        let outside_forms = array(field("outsideForms")?, "motion.outsideForms")?.iter().map(outside_form).collect::<Result<Vec<OutsideForm>, String>>()?;
        let trap_id = text(motion.get("trapBeamId").filter(|v| !v.is_null()).ok_or(NEEDS_TRAP)?, "motion.trapBeamId")?;
        let trap_beam = beams.iter().position(|b| b.id == trap_id).ok_or_else(|| format!("The motion block's trapBeamId {trap_id} names none of its beams"))?;
        let emission: Vec<Mat> = array(field("emission")?, "motion.emission")?.iter().map(|m| operator(m, "An emission operator")).collect::<Result<_, _>>()?;
        let emission: [Mat; 3] = emission.try_into().map_err(|_| "The motion block has three emission operators, one per lab axis".to_string())?;
        let initial_density = matrix(get(model, "initialReal", "the model")?, get(model, "initialImag", "the model")?, INITIAL_DENSITY)?;
        let request = Request {
            states,
            hamiltonian: operator(field("hamiltonian")?, "The motion block's H0")?,
            frame_frequencies_mhz,
            frequencies_mhz,
            beams,
            outside_forms,
            trap_beam,
            emission,
            mass_kg,
            temperature_uk,
            initial_density,
            times_us: if mean_only { vec![] } else { (0..samples).map(|i| duration * i as f64 / (samples - 1) as f64).collect() },
            mean_horizons_us: if mean_only || with_mean { MEAN_HORIZONS_US.to_vec() } else { vec![] },
            control,
        };
        request.validate()?;
        Ok(request)
    }

    /// The request's own checks (spec §1; judgement "请求合不合格", `20_ownership.md` §2), in the order a request is
    /// read: the states (ground first), H0 (diagonal, real), the frames (every ground state at 0, every excited state at
    /// the carrier ν, the last frequency axis: the frames are then exact integer vectors, `Scene`), the beams and their
    /// forms (one form per frequency), the tweezer (a Gaussian beam, the one beam of its frequency: no reflected tweezer),
    /// the other light on D1/D2 (`D_LINES_UM`), the emission (ground ← excited), the atom, the initial state (a legal
    /// density, diagonal; of a moving atom on the ground states), the times (from 0, evenly spaced, at most
    /// `MOST_SAMPLES` and `LONGEST_TIME_US`; none only where long-time means are asked), the means' times (ascending,
    /// positive, of a held atom only). A held atom's tweezer needs no waist (the atom sits at its focus) and its
    /// initial state may hold excited states (no well is prepared). Every beam is paraxial with a constant polarization vector by the request's construction: a
    /// beam is its focus field E_q and a plane wave or the paraxial Gaussian mode (`Beam::amplitude`). These are what
    /// makes the node tables' single axis s hold by construction (`13_node.md` §2.2). Guarantee: Ok exactly when all
    /// hold, else the contract's reason. Work: none counted.
    pub fn validate(&self) -> Result<(), String> {
        let square = |m: &Mat, what: &str| -> Result<(), String> {
            if m.rows != STATES || m.cols != STATES || m.data.len() != STATES * STATES {
                return Err(format!("{what} must be a 32 x 32 row-major matrix"));
            }
            if m.data.iter().any(|z| !(z.re.is_finite() && z.im.is_finite())) {
                return Err(format!("{what} has a nonfinite entry"));
            }
            Ok(())
        };
        if self.states.len() != STATES {
            return Err(FULL_MODEL.into());
        }
        // The basis holds the ground manifold first: from here on a ground state is an index.
        let levels = self.levels()?;
        if let Some(s) = levels.iter().enumerate().position(|(s, level)| level.is_ground() != (s < GROUND)) {
            return Err(format!("The model basis holds its {GROUND} ground states first and no other: {} is out of place", self.states[s]));
        }
        // An operator of only (row, column) entries the rule allows.
        let only = |m: &Mat, allowed: &dyn Fn(usize, usize) -> bool| (0..STATES).all(|i| (0..STATES).all(|j| allowed(i, j) || m[(i, j)] == C64::ZERO));
        square(&self.hamiltonian, "The motion block's H0")?;
        if !only(&self.hamiltonian, &|i, j| i == j) || (0..STATES).any(|i| self.hamiltonian[(i, i)].im != 0.0) {
            return Err("H0 must be diagonal and real in the model basis".into());
        }
        if self.frame_frequencies_mhz.len() != STATES || !self.frame_frequencies_mhz.iter().all(|x| x.is_finite()) {
            return Err("The motion block needs the 32 states' frame frequencies".into());
        }
        if self.frequencies_mhz.is_empty() || !self.frequencies_mhz.iter().all(|x| x.is_finite()) {
            return Err("The frequency axes must be finite, the carrier last".into());
        }
        let carrier = self.frequencies_mhz[self.frequencies_mhz.len() - 1];
        if (0..STATES).any(|s| self.frame_frequencies_mhz[s] != if s < GROUND { 0.0 } else { carrier }) {
            return Err("The frames are 0 for the ground states and the carrier (the last frequency axis) for the excited states".into());
        }
        let axes = self.frequencies_mhz.len();
        for b in &self.beams {
            let norm = (b.direction.iter().map(|x| x * x).sum::<f64>()).sqrt();
            if !(norm.is_finite() && norm > 0.0 && b.wave_number.is_finite() && b.wave_number > 0.0)
                || b.waist.is_some_and(|w| !(w.is_finite() && w > 0.0))
                || b.frequency_index.len() != axes
            {
                return Err(format!("Beam {} needs a finite direction, a positive wave number, a positive waist if focused and an index on the {axes} frequency axes", b.id));
            }
            square(&b.coupling, "A beam's coupling")?;
            square(&b.counter_coupling, "A beam's counter-rotating coupling")?;
            let excitation = |i: usize, j: usize| i >= GROUND && j < GROUND;
            if !only(&b.coupling, &excitation) || !only(&b.counter_coupling, &excitation) {
                return Err(format!("Beam {}'s couplings must be excited ← ground", b.id));
            }
            if b.field.iter().any(|z| !(z.re.is_finite() && z.im.is_finite())) {
                return Err(format!("Beam {}'s electric field has a nonfinite entry", b.id));
            }
            if b.field.iter().all(|&z| z == C64::ZERO) {
                return Err(format!("Beam {}'s electric field is zero: the app sends only the beams that shine", b.id));
            }
        }
        for f in &self.outside_forms {
            if f.frequency_index.len() != axes {
                return Err(format!("An outside form needs an index on the {axes} frequency axes"));
            }
            for m in &f.matrices {
                square(m, "An outside form's matrix")?;
            }
            if f.transitions.iter().any(|t| t.mixing.iter().chain(&t.shift).any(|m| m.len() != STATES || m.iter().any(|x| !x.is_finite()))) {
                return Err(format!("An outside transition's mixing and shift have {STATES} finite numbers a coordinate, one per state"));
            }
            if !self.beams.iter().any(|b| b.frequency_index == f.frequency_index) {
                return Err("An outside form's frequency has no beam".into());
            }
        }
        for b in &self.beams {
            let forms = self.outside_forms.iter().filter(|f| f.frequency_index == b.frequency_index).count();
            if forms != 1 {
                return Err(format!("Beam {}'s frequency has {forms} outside forms, not one", b.id));
            }
        }
        if self.trap_beam >= self.beams.len() {
            return Err("The motion block's trap beam names none of its beams".into());
        }
        if self.beams[self.trap_beam].waist.is_none() {
            return Err(NO_WAIST.into());
        }
        // The tweezer's light is the one beam the user names: a beam of its frequency beside it -- its reflection or
        // another beam of the same laser -- is neither tweezer light nor other light (the user's rule, 2026-11-20).
        let tweezer = &self.beams[self.trap_beam];
        if let Some(b) = self.beams.iter().enumerate().find(|&(l, b)| l != self.trap_beam && b.frequency_index == tweezer.frequency_index).map(|(_, b)| b) {
            return Err(format!(
                "光束 {}（{}）与光镊 {}（{}）同频：光镊的光只有指定的那一束，光镊不能有反射光或同一激光的其他光束",
                b.name, b.id, tweezer.name, tweezer.id
            ));
        }
        // Light other than the tweezer couples the 32 states on D1 and D2 alone (an allowed approximation).
        for (_, b) in self.beams.iter().enumerate().filter(|&(l, _)| l != self.trap_beam) {
            let wavelength = std::f64::consts::TAU / b.wave_number;
            if !(D_LINES_UM.0..=D_LINES_UM.1).contains(&wavelength) {
                return Err(format!(
                    "光束 {}（{}）的波长 {:.1} nm 不在 D1/D2 的 {:.0}–{:.0} nm 内：光镊以外的光只按 D1/D2 线计算",
                    b.name,
                    b.id,
                    wavelength * 1e3,
                    D_LINES_UM.0 * 1e3,
                    D_LINES_UM.1 * 1e3
                ));
            }
        }
        for m in &self.emission {
            square(m, "An emission operator")?;
            if !only(m, &|i, j| i < GROUND && j >= GROUND) {
                return Err("The emission operators must be ground ← excited".into());
            }
        }
        if !(self.mass_kg.is_finite() && self.mass_kg > 0.0 && self.temperature_uk.is_none_or(|t| t.is_finite() && t > 0.0)) {
            return Err(ATOM.into());
        }
        if self.temperature_uk.is_some() && !self.mean_horizons_us.is_empty() {
            return Err(TRAJECTORY_ALONE.into());
        }
        if self.mean_horizons_us.iter().any(|&t| !(t.is_finite() && t > 0.0 && t <= LONGEST_TIME_US)) || self.mean_horizons_us.windows(2).any(|w| !(w[0] < w[1])) {
            return Err(format!("The long-time means are asked at ascending positive times of at most {} s", LONGEST_TIME_US / 1e6));
        }
        square(&self.initial_density, INITIAL_DENSITY)?;
        self.check_density()?;
        self.check_times()
    }

    /// The 32 labels read as `Level`s, in the basis order, or why a label is not one. Work: none counted.
    pub fn levels(&self) -> Result<Vec<Level>, String> {
        self.states.iter().map(|s| Level::parse(s)).collect()
    }

    /// The initial density (a finite 32 × 32 matrix): its trace one and Hermitian, positive semidefinite, diagonal in the
    /// model basis, on the ground states (contract §2.4). A density's entries are assembled from at most 32 terms of size
    /// at most one, so its trace and its Hermiticity hold to γ₃₂ (`units::rounding`); a diagonal density's eigenvalues are
    /// its diagonal, nonnegative to the same rounding; and to the same rounding an excited state's entry is no
    /// population (`ON_GROUND`).
    fn check_density(&self) -> Result<(), String> {
        let rho = &self.initial_density;
        let within = rounding(STATES);
        let trace = (0..STATES).fold(C64::ZERO, |t, i| t + rho[(i, i)]);
        let hermitian = (0..STATES).all(|i| (0..STATES).all(|j| (rho[(i, j)] - rho[(j, i)].conj()).abs() <= within));
        if !((trace - C64::ONE).abs() <= within && hermitian) {
            return Err("Initial density fails the trace/Hermitian checks".into());
        }
        if (0..STATES).any(|i| (0..STATES).any(|j| i != j && rho[(i, j)] != C64::ZERO)) {
            return Err("The initial density must be diagonal in the model basis".into());
        }
        if (0..STATES).any(|i| rho[(i, i)].re < -within) {
            return Err("Initial density is not positive semidefinite".into());
        }
        if self.temperature_uk.is_some() && (GROUND..STATES).any(|s| rho[(s, s)].re > within) {
            return Err(ON_GROUND.into());
        }
        Ok(())
    }

    /// The output times: at least two, the first at 0, at most `MOST_SAMPLES`, the last at most `LONGEST_TIME_US`,
    /// increasing and evenly spaced -- t_i = i·t_last/(n − 1) to the rounding of the grid's own construction and of this
    /// check (each t_i two operations from exact, i·Δ three: γ₆ of t_last).
    fn check_times(&self) -> Result<(), String> {
        let t = &self.times_us;
        if t.is_empty() && !self.mean_horizons_us.is_empty() {
            return Ok(());
        }
        if t.len() < 2 || t[0] != 0.0 {
            return Err("A 3D motion solve needs at least two times, the first at 0".into());
        }
        if t.len() > MOST_SAMPLES {
            return Err(format!("A trajectory has 2 to {MOST_SAMPLES} samples (requested {})", t.len()));
        }
        let last = t[t.len() - 1];
        if last > LONGEST_TIME_US {
            return Err(format!("The trajectory duration is limited to {} s (requested {} s)", LONGEST_TIME_US / 1e6, last / 1e6));
        }
        let interval = last / (t.len() - 1) as f64;
        if !(last.is_finite() && interval > 0.0) || t.iter().enumerate().any(|(i, &x)| !((x - i as f64 * interval).abs() <= rounding(6) * last)) {
            return Err("A 3D motion solve needs evenly spaced times".into());
        }
        Ok(())
    }
}

/// The rest-frame frequency (rad/µs) of a frequency index on the request's axes, Σ_i c_i·Φ_i, the axes Φ_i in rad/µs
/// (2π times `frequencies_mhz`); only the nonzero coefficients are summed, so the zero index is exactly zero.
pub(crate) fn frequency_of(axes: &[f64], index: &[i32]) -> f64 {
    index.iter().zip(axes).filter(|(&c, _)| c != 0).map(|(&c, &x)| f64::from(c) * x).sum()
}

/// A beam of the motion block.
fn beam(b: &Value) -> Result<Beam, String> {
    let o = object(b, "a beam", Some(&BEAM_FIELDS))?;
    let id = text(get(o, "id", "a beam")?, "a beam's id")?.to_owned();
    let what = format!("beam {id}");
    let at = |key: &str| get(o, key, &what);
    // The contract's fields that the solver does not read (the couplings and the field hold the intensity, the outside
    // forms every beam's outside shift): present, no more.
    at("intensityMWcm2")?;
    at("outsideShift")?;
    let field = array(at("electricField")?, "a beam's electricField")?
        .iter()
        .map(|z| {
            let z = object(z, "an electric field component", Some(&AMPLITUDE_FIELDS))?;
            Ok(C64::new(number(get(z, "re", "a component")?, "re")?, number(get(z, "im", "a component")?, "im")?))
        })
        .collect::<Result<Vec<C64>, String>>()?
        .try_into()
        .map_err(|_| invalid(format!("{what}'s electricField must have three components")))?;
    Ok(Beam {
        name: text(at("name")?, "a beam's name")?.to_owned(),
        direction: triple(at("direction")?, "a beam's direction")?,
        wave_number: number(at("waveNumberPerUm")?, "a beam's waveNumberPerUm")?,
        waist: o.get("waistUm").filter(|v| !v.is_null()).map(|w| number(w, "a beam's waistUm")).transpose()?,
        frequency_index: integers(at("frequencyIndex")?, "a beam's frequencyIndex")?,
        coupling: operator(at("coupling")?, "A beam's coupling")?,
        counter_coupling: operator(at("counterCoupling")?, "A beam's counter-rotating coupling")?,
        field,
        id,
    })
}

/// An outside form of the motion block.
fn outside_form(f: &Value) -> Result<OutsideForm, String> {
    let o = object(f, "an outside form", Some(&FORM_FIELDS))?;
    let frequency_index = integers(get(o, "frequencyIndex", "an outside form")?, "an outside form's frequencyIndex")?;
    let matrices = array(get(o, "matrices", "an outside form")?, "an outside form's matrices")?
        .iter()
        .map(|m| operator(m, "An outside form's matrix"))
        .collect::<Result<Vec<Mat>, String>>()?;
    let transitions = array(get(o, "transitions", "an outside form")?, "an outside form's transitions")?
        .iter()
        .map(|t| {
            let t = object(t, "an outside transition", Some(&TRANSITION_FIELDS))?;
            let form = |key: &str| -> Result<[Vec<f64>; 9], String> {
                let what = format!("an outside transition's {key}");
                let rows = array(get(t, key, "an outside transition")?, &what)?.iter().map(|m| numbers(m, &what)).collect::<Result<Vec<Vec<f64>>, String>>()?;
                rows.try_into().map_err(|_| format!("An outside transition's {key} has nine coordinates"))
            };
            Ok(Transition { name: text(get(t, "name", "an outside transition")?, "an outside transition's name")?.to_string(), mixing: form("mixing")?, shift: form("shift")? })
        })
        .collect::<Result<Vec<Transition>, String>>()?;
    Ok(OutsideForm { frequency_index, matrices: matrices.try_into().map_err(|_| "An outside form has nine matrices".to_string())?, transitions })
}

#[cfg(test)]
mod tests;
