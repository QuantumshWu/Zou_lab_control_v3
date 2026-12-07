//! Named minimal scenes for the unit tests of every crate (spec `11_atom_scene.md` §6; compiled with the tests or
//! the `testing` feature only). Their parameters are written here; no external file is read.
//!
//! Each scene is a request of the contract's shape for the real Rb87 atom: the 32 states (ground F = 1, 2; D1 F′ = 1,
//! 2; D2 F′ = 0…3, each m ascending), H0 with the hyperfine levels, a Zeeman shift along the quantization axis and the
//! outside forms' focus value, the dipole's spherical components from the Wigner–Eckart theorem, every beam's couplings
//! X_l = Σ_q E_lq D_q and R_l = Σ_q (−1)^q E*_{l,−q} D_q, and the emission C_a = W(ω_eg)·κ Σ_q W_aq D_q† with κ set by the
//! D2 linewidth. The frame is the D2 line's centre (the carrier, the last frequency axis); the tweezer (852 nm, π along
//! z, travelling along x, waist 1 µm, its own frequency axis) is in every scene. The parameters are the atom's (Steck,
//! Rubidium 87 D Line Data) and the scenes' own; they are test inputs, read by no solver.
//!
//! The names:
//! - `tweezer`: the tweezer alone;
//! - `two-level-rest`: the tweezer and a weak σ+ beam along the axis on the closed F = 2 → F′ = 3 line, the atom in
//!   ground-2-2 at 1 µK (nearly at rest): a two-level system;
//! - `travelling`: the tweezer and one travelling π beam along x, 10 MHz red of F = 2 → F′ = 3;
//! - `standing-1d`: the tweezer and two counter-propagating beams along z of one frequency, lin ∥ lin (a 1D standing
//!   wave);
//! - `tweezer-beam`: the tweezer and one focused beam (waist 500 µm) along y;
//! - `six-beam-3d`: the tweezer and six σ± beams along ±x, ±y, ±z (three dimensions);
//!
//! and the angled variants `<name>~tilt<degrees>` (the quantization axis, the magnetic field's, turned about y by the
//! angle: the light stays on the lab axes) and `<name>~ellip<degrees>` (every linearly polarized beam made elliptical,
//! cos θ ε₁ + i sin θ (k̂ × ε₁)); both may be given, `name~tilt20~ellip10`.

use crate::request::{Beam, OutsideForm, Request, GROUND, STATES};
use motion_core::units::{HBAR, SPEED_OF_LIGHT};
use motion_core::{Mat, C64};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

/// The D2 and D1 line centres (MHz).
const D2_MHZ: f64 = 384_230_484.468_5;
const D1_MHZ: f64 = 377_107_463.380;
/// The ground hyperfine levels' shifts from the centre (MHz), F = 1, 2.
const GROUND_HFS: [f64; 2] = [-4_271.676_631_815_181, 2_563.005_979_089_109];
/// 5P₁/₂'s, F′ = 1, 2 (A = 408.328 MHz).
const D1_HFS: [f64; 2] = [-510.410, 306.246];
/// 5P₃/₂'s, F′ = 0…3.
const D2_HFS: [f64; 4] = [-302.073_8, -229.851_8, -72.911_2, 193.740_7];
/// The Landé factors g_F: ground F = 1, 2; D1 F′ = 1, 2; D2 F′ = 0…3.
const G_GROUND: [f64; 2] = [-0.5, 0.5];
const G_D1: [f64; 2] = [-1.0 / 6.0, 1.0 / 6.0];
const G_D2: [f64; 4] = [0.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
/// μ_B/h (MHz/G).
const BOHR_MHZ_PER_G: f64 = 1.399_624_49;
/// The reduced dipoles ⟨J||er||J′⟩ (units of e·a₀) of D1 and D2, and e·a₀ (C·m).
const DIPOLE_D1: f64 = 2.992;
const DIPOLE_D2: f64 = 4.227;
const EA0: f64 = 8.478_353_6e-30;
/// The D2 linewidth Γ/2π (MHz).
const GAMMA_D2_MHZ: f64 = 6.0666;
/// The mass of Rb87 (kg) as the app sends it.
const MASS_KG: f64 = 1.4432e-25;
/// The tweezer: wavelength (µm), waist (µm), focus field (V/m).
const TWEEZER_UM: f64 = 0.852;
const TWEEZER_WAIST: f64 = 1.0;
const TWEEZER_FIELD: f64 = 1.5e6;
/// The other light's focus field (V/m) and its detuning from F = 2 → F′ = 3 (MHz).
const BEAM_FIELD: f64 = 5.0;
const DETUNING_MHZ: f64 = -10.0;
/// The scalar outside form of every frequency (rad/µs per (V/m)²): a small polarizability of the levels outside the
/// model, the same for every state.
const OUTSIDE: f64 = -1e-12;
/// The magnetic field (G) along the quantization axis.
const FIELD_G: f64 = 3.0;

/// n! as a float (n small).
fn factorial(n: i64) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

/// x/2 for an even doubled value.
fn half(x: i64) -> i64 {
    assert!(x % 2 == 0, "a whole number");
    x / 2
}

/// The Wigner 3j symbol of doubled arguments (Racah's formula).
pub(crate) fn three_j(j1: i64, j2: i64, j3: i64, m1: i64, m2: i64, m3: i64) -> f64 {
    if m1 + m2 + m3 != 0 || j3 > j1 + j2 || j3 < (j1 - j2).abs() || m1.abs() > j1 || m2.abs() > j2 || m3.abs() > j3 {
        return 0.0;
    }
    let f = |x: i64| factorial(half(x));
    let triangle = f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3) / f(j1 + j2 + j3 + 2);
    let pre = triangle.sqrt() * (f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)).sqrt();
    let sign = if half(j1 - j2 - m3) % 2 == 0 { 1.0 } else { -1.0 };
    let mut sum = 0.0;
    for k in 0..=(j1 + j2 + j3) / 2 {
        let args = [2 * k, j3 - j2 + 2 * k + m1, j3 - j1 + 2 * k - m2, j1 + j2 - j3 - 2 * k, j1 - 2 * k - m1, j2 - 2 * k + m2];
        if args.iter().any(|&a| a < 0) {
            continue;
        }
        let term = 1.0 / args.iter().map(|&a| f(a)).product::<f64>();
        sum += if k % 2 == 0 { term } else { -term };
    }
    sign * pre * sum
}

/// The Wigner 6j symbol {j1 j2 j3; j4 j5 j6} of doubled arguments (Racah's formula).
pub(crate) fn six_j(j1: i64, j2: i64, j3: i64, j4: i64, j5: i64, j6: i64) -> f64 {
    let f = |x: i64| factorial(half(x));
    let triad = |a: i64, b: i64, c: i64| -> Option<f64> {
        (c <= a + b && c >= (a - b).abs() && (a + b + c) % 2 == 0).then(|| (f(a + b - c) * f(a - b + c) * f(-a + b + c) / f(a + b + c + 2)).sqrt())
    };
    let (Some(t1), Some(t2), Some(t3), Some(t4)) = (triad(j1, j2, j3), triad(j1, j5, j6), triad(j4, j2, j6), triad(j4, j5, j3)) else {
        return 0.0;
    };
    let a = [j1 + j2 + j3, j1 + j5 + j6, j4 + j2 + j6, j4 + j5 + j3];
    let b = [j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4];
    let (mut t, high) = (*a.iter().max().unwrap(), *b.iter().min().unwrap());
    let mut sum = 0.0;
    while t <= high {
        let denominator: f64 = a.iter().map(|&x| f(t - x)).product::<f64>() * b.iter().map(|&x| f(x - t)).product::<f64>();
        let term = f(t + 2) / denominator;
        sum += if half(t) % 2 == 0 { term } else { -term };
        t += 2;
    }
    t1 * t2 * t3 * t4 * sum
}

/// One model state: its manifold's label, J doubled, F, m, hyperfine shift (MHz), g_F, line centre (MHz).
struct State {
    manifold: &'static str,
    j2: i64,
    f: i64,
    m: i64,
    shift: f64,
    g: f64,
    line: f64,
}

/// The 32 states in the model basis: ground first, then D1, then D2, each F ascending and m ascending.
fn states() -> Vec<State> {
    let mut out = Vec::new();
    let mut push = |manifold: &'static str, j2: i64, fs: &[i64], shifts: &[f64], gs: &[f64], line: f64| {
        for (i, &f) in fs.iter().enumerate() {
            for m in -f..=f {
                out.push(State { manifold, j2, f, m, shift: shifts[i], g: gs[i], line });
            }
        }
    };
    push("ground", 1, &[1, 2], &GROUND_HFS, &G_GROUND, 0.0);
    push("D1", 1, &[1, 2], &D1_HFS, &G_D1, D1_MHZ);
    push("D2", 3, &[0, 1, 2, 3], &D2_HFS, &G_D2, D2_MHZ);
    out
}

/// D_q (q = −1, 0, +1) on the model basis (rad/µs per V/m, excited ← ground): ⟨F′m′|d_q|Fm⟩ =
/// ⟨F′||d||F⟩ (−1)^{F′−m′} (F′ 1 F; −m′ q m), ⟨F′||d||F⟩ = ⟨J′||d||J⟩ (−1)^{F+J′+1+I} √((2F+1)(2J′+1)) {J J′ 1; F′ F I}.
fn dipoles(states: &[State]) -> [Mat; 3] {
    let i2 = 3; // I = 3/2, doubled
    std::array::from_fn(|qi| {
        let q = qi as i64 - 1;
        let mut d = Mat::zeros(STATES, STATES);
        for (e, se) in states.iter().enumerate().skip(GROUND) {
            for (g, sg) in states.iter().enumerate().take(GROUND) {
                let reduced = if se.manifold == "D1" { DIPOLE_D1 } else { DIPOLE_D2 } * EA0 / HBAR * 1e-6;
                let (fe, fg) = (2 * se.f, 2 * sg.f);
                let sign = if half(fg + se.j2 + 2 + i2) % 2 == 0 { 1.0 } else { -1.0 };
                let hyperfine = reduced * sign * (((fg + 1) * (se.j2 + 1)) as f64).sqrt() * six_j(1, se.j2, 2, fe, fg, i2);
                let phase = if (se.f - se.m) % 2 == 0 { 1.0 } else { -1.0 };
                d[(e, g)] = C64::real(hyperfine * phase * three_j(fe, 2, fg, -2 * se.m, 2 * q, 2 * sg.m));
            }
        }
        d
    })
}

/// The standard spherical vectors e_q's components `[c][q]` (c = x, y, z; e_{−1} = (x − iy)/√2, e_0 = z,
/// e_{+1} = −(x + iy)/√2).
fn spherical() -> [[C64; 3]; 3] {
    let r = FRAC_1_SQRT_2;
    [[C64::real(r), C64::ZERO, C64::real(-r)], [C64::new(0.0, -r), C64::ZERO, C64::new(0.0, -r)], [C64::ZERO, C64::ONE, C64::ZERO]]
}

/// One beam of a scene on the lab axes: its id, direction, waist, polarization (complex, transverse, unit), focus field
/// (V/m), frequency index and wavelength (µm).
struct Light {
    id: &'static str,
    direction: [f64; 3],
    waist: Option<f64>,
    polarization: [C64; 3],
    field: f64,
    index: Vec<i32>,
    wavelength: f64,
}

fn real(v: [f64; 3]) -> [C64; 3] {
    v.map(C64::real)
}

/// (a + i·sign·b)/√2.
fn circular(a: [f64; 3], b: [f64; 3], sign: f64) -> [C64; 3] {
    std::array::from_fn(|i| C64::new(a[i] * FRAC_1_SQRT_2, sign * b[i] * FRAC_1_SQRT_2))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The minimal scene of a name (module documentation) as a request. Precondition: a listed name, with its variants.
/// Guarantee: the request passes `Request::validate`. Work: none counted. Panics on an unknown name.
pub fn scene(name: &str) -> Request {
    let mut parts = name.split('~');
    let base = parts.next().expect("a name");
    let (mut tilt, mut ellip) = (0.0f64, 0.0f64);
    for variant in parts {
        if let Some(d) = variant.strip_prefix("tilt") {
            tilt = d.parse::<f64>().expect("tilt<degrees>").to_radians();
        } else if let Some(d) = variant.strip_prefix("ellip") {
            ellip = d.parse::<f64>().expect("ellip<degrees>").to_radians();
        } else {
            panic!("unknown variant {variant} of {name}");
        }
    }
    let states = states();
    let d = dipoles(&states);
    // The quantization frame Q = R_y(tilt) (lab ← frame) and W = Q·E: E_q = Σ_b W_bq*·E_b.
    let rotation = [[tilt.cos(), 0.0, tilt.sin()], [0.0, 1.0, 0.0], [-tilt.sin(), 0.0, tilt.cos()]];
    let e = spherical();
    let w: [[C64; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|q| (0..3).fold(C64::ZERO, |s, c| s + e[c][q] * rotation[a][c])));
    // The frequency axes: the tweezer's detuning from the frame (its index −1), the other light's (index 1), the
    // carrier (the D2 centre).
    let tweezer_mhz = SPEED_OF_LIGHT / TWEEZER_UM - D2_MHZ;
    let light_mhz = D2_HFS[3] - GROUND_HFS[1] + DETUNING_MHZ;
    let axes = vec![-tweezer_mhz, light_mhz, D2_MHZ];
    let cooling_um = SPEED_OF_LIGHT / (D2_MHZ + light_mhz);
    let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let minus = |v: [f64; 3]| v.map(|c: f64| -c);
    let tweezer = Light { id: "tweezer", direction: x, waist: Some(TWEEZER_WAIST), polarization: real(z), field: TWEEZER_FIELD, index: vec![-1, 0, 0], wavelength: TWEEZER_UM };
    let beam = |id: &'static str, direction: [f64; 3], waist: Option<f64>, polarization: [C64; 3]| Light { id, direction, waist, polarization, field: BEAM_FIELD, index: vec![0, 1, 0], wavelength: cooling_um };
    let mut lights = vec![tweezer];
    let mut initial = "ground-2-0";
    let mut temperature = 30.0;
    match base {
        "tweezer" => {}
        "two-level-rest" => {
            // σ+ about the quantization axis z: e_{+1} = −(x + iy)/√2.
            lights.push(beam("probe", z, None, circular(minus(x), minus(y), 1.0)));
            initial = "ground-2-2";
            temperature = 1.0;
        }
        "travelling" => lights.push(beam("probe", x, None, real(z))),
        "standing-1d" => {
            lights.push(beam("plus", z, None, real(x)));
            lights.push(beam("minus", minus(z), None, real(x)));
        }
        "tweezer-beam" => lights.push(beam("probe", y, Some(500.0), real(z))),
        "six-beam-3d" => {
            for (id, k, a, sign) in [("plus-x", x, y, 1.0), ("minus-x", minus(x), y, 1.0), ("plus-y", y, z, -1.0), ("minus-y", minus(y), z, -1.0), ("plus-z", z, x, 1.0), ("minus-z", minus(z), x, 1.0)] {
                lights.push(beam(id, k, None, circular(a, cross(k, a), sign)));
            }
        }
        _ => panic!("unknown scene {name}"),
    }
    // The ellipticity variant on every linearly polarized beam.
    for l in lights.iter_mut() {
        if ellip != 0.0 && l.polarization.iter().all(|z| z.im == 0.0) {
            let a: [f64; 3] = l.polarization.map(|z| z.re);
            let b = cross(l.direction, a);
            l.polarization = std::array::from_fn(|i| C64::new(ellip.cos() * a[i], ellip.sin() * b[i]));
        }
    }
    // The beams: E_q = Σ_b W_bq*·E_b, X = Σ_q E_q D_q, R = Σ_q (−1)^q E*_{−q} D_q.
    let beams: Vec<Beam> = lights
        .iter()
        .map(|l| {
            let field: [C64; 3] = std::array::from_fn(|q| (0..3).fold(C64::ZERO, |s, b| s + w[b][q].conj() * l.polarization[b]) * l.field);
            let counter = [-field[2].conj(), field[1].conj(), -field[0].conj()];
            let mut coupling = Mat::zeros(STATES, STATES);
            let mut counter_coupling = Mat::zeros(STATES, STATES);
            for q in 0..3 {
                coupling.add_scaled(field[q], &d[q]);
                counter_coupling.add_scaled(counter[q], &d[q]);
            }
            Beam { id: l.id.into(), name: l.id.into(), direction: l.direction, wave_number: TAU / l.wavelength, waist: l.waist, frequency_index: l.index.clone(), coupling, counter_coupling, field }
        })
        .collect();
    // One scalar outside form per frequency: O(E) = OUTSIDE·|E|² on every state.
    let mut indices: Vec<Vec<i32>> = beams.iter().map(|b| b.frequency_index.clone()).collect();
    indices.dedup();
    let scalar = Mat { rows: STATES, cols: STATES, data: Mat::identity(STATES).data.iter().map(|z| *z * OUTSIDE).collect() };
    let outside_forms: Vec<OutsideForm> = indices
        .iter()
        .map(|index| OutsideForm { frequency_index: index.clone(), matrices: std::array::from_fn(|i| if i < 3 { scalar.clone() } else { Mat::zeros(STATES, STATES) }), transitions: vec![] })
        .collect();
    // H0: the levels, the Zeeman shift along the quantization axis, the outside forms' focus value (|E_ω(0)|²).
    let focus: f64 = indices
        .iter()
        .map(|index| {
            let e: [C64; 3] = std::array::from_fn(|q| beams.iter().filter(|b| &b.frequency_index == index).fold(C64::ZERO, |s, b| s + b.field[q]));
            OUTSIDE * e.iter().map(|z| z.norm_sqr()).sum::<f64>()
        })
        .sum();
    let energy: Vec<f64> =
        states.iter().map(|s| TAU * (s.line - if s.manifold == "ground" { 0.0 } else { D2_MHZ } + s.shift + s.g * BOHR_MHZ_PER_G * FIELD_G * s.m as f64) + focus).collect();
    let mut hamiltonian = Mat::zeros(STATES, STATES);
    for (s, &x) in energy.iter().enumerate() {
        hamiltonian[(s, s)] = C64::real(x);
    }
    let frames: Vec<f64> = (0..STATES).map(|s| if s < GROUND { 0.0 } else { D2_MHZ }).collect();
    // The emission: C_a[g, e] = W(ω_eg)·κ·Σ_q W_aq D_q[e, g]*, κ by the D2 linewidth on its first state.
    let omega = |g: usize, e: usize| energy[e] - energy[g] + TAU * frames[e];
    let weight = |w: f64| (w / SPEED_OF_LIGHT).powf(1.5);
    let first = GROUND + 8;
    let strength: f64 = (0..GROUND).map(|g| weight(omega(g, first)).powi(2) * (0..3).map(|q| d[q][(first, g)].norm_sqr()).sum::<f64>()).sum();
    let kappa = (TAU * GAMMA_D2_MHZ / strength).sqrt();
    let emission: [Mat; 3] = std::array::from_fn(|a| {
        let mut c = Mat::zeros(STATES, STATES);
        for g in 0..GROUND {
            for e in GROUND..STATES {
                let lowered = (0..3).fold(C64::ZERO, |s, q| s + w[a][q] * d[q][(e, g)].conj());
                c[(g, e)] = lowered * (kappa * weight(omega(g, e)));
            }
        }
        c
    });
    let labels: Vec<String> = states.iter().map(|s| format!("{}-{}-{}", s.manifold, s.f, s.m)).collect();
    let start = labels.iter().position(|l| l == initial).expect("an initial state");
    let mut initial_density = Mat::zeros(STATES, STATES);
    initial_density[(start, start)] = C64::ONE;
    Request {
        states: labels,
        hamiltonian,
        frame_frequencies_mhz: frames,
        frequencies_mhz: axes,
        beams,
        outside_forms,
        trap_beam: 0,
        emission,
        mass_kg: MASS_KG,
        temperature_uk: temperature,
        initial_density,
        times_us: (0..11).map(|i| i as f64).collect(),
    }
}

/// The request with every beam but the trap's dimmed by `factor` in field (its couplings and its field; its outside
/// shift, a form in the field, by factor²): the same scene with light that couples the hyperfine levels weakly, for the
/// tests that need a model the split's bound admits (`motion_model::Split`). Work: none counted.
pub fn dimmed(mut request: Request, factor: f64) -> Request {
    let trap = request.trap_beam;
    for (i, b) in request.beams.iter_mut().enumerate() {
        if i == trap {
            continue;
        }
        for z in b.coupling.data.iter_mut().chain(b.counter_coupling.data.iter_mut()) {
            *z = z.scale(factor);
        }
        b.field = b.field.map(|z| z.scale(factor));
    }
    request
}
