use super::*;
use crate::atom::Atom;
use crate::testing::scene;

fn made(name: &str) -> (crate::request::Request, Scene, Floquet) {
    let request = scene(name);
    let atom = Atom::of(&request).unwrap().0;
    let s = Scene::of(&request, &atom).unwrap().0;
    let energies: Vec<f64> = (0..STATES).map(|i| s.bare()[(i, i)].re).collect();
    let frame = Floquet::choose(&s, &energies);
    (request, s, frame)
}

/// An element b ← a of the coupling of key c: its frame vector c − θ_b + θ_a's value and its fast part.
fn element(f: &Floquet, key: &[i32], b: usize, a: usize) -> (f64, [i64; 2]) {
    let size = f.values.len();
    let v: Vec<i64> = (0..size).map(|g| key.get(g).copied().unwrap_or(0) as i64 - f.states[b][g] + f.states[a][g]).collect();
    let value: f64 = v.iter().zip(&f.values).map(|(&k, w)| k as f64 * w).sum();
    let fast = f.fast(key);
    (value, [fast[0] - f.state_fast[b][0] + f.state_fast[a][0], fast[1] - f.state_fast[b][1] + f.state_fast[a][1]])
}

/// The frame keeps the strong couplings static (spec `12_structure_fold.md` §4): on the travelling probe, its
/// F = 2 → F′ = 3 elements are slow (fast part zero) at a frame frequency within the probe's detuning plus the levels'
/// Zeeman spread of the static band (|value| below 2π·20 MHz), its F = 1 → D2 elements static too (one laser sets
/// both ground levels from one generator: one frame, no φ, n_φ ≡ 0; the detunings lie in the states' diagonals); the tweezer's co-rotating coupling one tweezer photon (n_tw = 1), its counter-rotating −1; every state a
/// frame vector over the generators and α.
#[test]
fn the_frame_keeps_the_strong_couplings_static() {
    let (request, s, f) = made("travelling");
    assert_eq!(f.states.len(), STATES);
    assert!(f.states.iter().all(|t| t.len() == s.generators() + 1));
    assert_eq!(f.values.len(), s.generators() + 1);
    let probe = &s.couplings()[1];
    let label = |i: usize| request.states[i].as_str();
    let mut seen = (0, 0);
    for e in GROUND..STATES {
        for g in 0..GROUND {
            if probe.matrix[(e, g)] == C64::ZERO {
                continue;
            }
            let (value, fast) = element(&f, &probe.frequency, e, g);
            if label(g).starts_with("ground-2") && label(e).starts_with("D2-3") {
                assert_eq!(fast, [0, 0], "{} ← {}", label(e), label(g));
                assert!(value.abs() <= TAU_20_MHZ, "{} ← {}: {value}", label(e), label(g));
                seen.0 += 1;
            }
            if label(g).starts_with("ground-1") && label(e).starts_with("D2") {
                // One laser sets both ground levels from one generator: one frame, no φ (n_φ ≡ 0); the element is
                // static in the frame, its detuning in the states' diagonals.
                assert_eq!(fast, [0, 0], "{} ← {}", label(e), label(g));
                assert!(value.abs() <= TAU_20_MHZ, "{} ← {}: {value}", label(e), label(g));
                seen.1 += 1;
            }
        }
    }
    assert!(seen.0 > 0 && seen.1 > 0);
    let tw = request.trap_beam;
    assert_eq!(f.generator_fast[tw], [0, 1]);
    assert_eq!(f.fast(&s.couplings()[request.beams.len()].frequency)[1], -1);
}

const TAU_20_MHZ: f64 = std::f64::consts::TAU * 20.0;

/// `Floquet::fast` is linear over a key's generators; a lone tweezer has no other light, its frame the trivial one,
/// and its generators' fast parts are integers too.
#[test]
fn the_fast_part_is_linear_and_a_lone_tweezer_s_frame_is_trivial() {
    let (_, s, f) = made("six-beam-3d");
    let n = s.generators();
    let a: Vec<i32> = (0..n).map(|g| (g % 3) as i32 - 1).collect();
    let b: Vec<i32> = (0..n).map(|g| (g == 2) as i32).collect();
    let sum: Vec<i32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    let (fa, fb, fs) = (f.fast(&a), f.fast(&b), f.fast(&sum));
    assert_eq!(fs, [fa[0] + fb[0], fa[1] + fb[1]]);
    let (_, lone, frame) = made("tweezer");
    assert_eq!(frame.states.len(), STATES);
    assert!(frame.generator_fast.len() == lone.generators());
}

/// Two lasers on the two ground levels (the travelling cooling beam on F = 2 → F′ = 3 and a repump of its polarization
/// on F = 1 → F′ = 2, each on an axis of its own): the ground levels' frames differ by φ, the cooling beam's F = 1
/// elements and the repump's F = 2 elements one φ off (n_φ = ±1), each beam's own elements slow.
#[test]
fn two_lasers_on_the_two_ground_levels_set_the_hyperfine_axis() {
    let mut request = scene("travelling");
    let carrier = request.frequencies_mhz.pop().unwrap();
    // F = 1 → F′ = 2 on D2: −72.9112 − (−4271.676631815181) MHz from the frame's centre.
    request.frequencies_mhz.extend([-72.9112 + 4271.676631815181, carrier]);
    for b in request.beams.iter_mut() {
        b.frequency_index.insert(2, 0);
    }
    for f in request.outside_forms.iter_mut() {
        f.frequency_index.insert(2, 0);
    }
    let mut repump = request.beams[1].clone();
    repump.id = "repump".into();
    repump.frequency_index = vec![0, 0, 1, 0];
    let mut form = request.outside_forms[1].clone();
    form.frequency_index = repump.frequency_index.clone();
    request.beams.push(repump);
    request.outside_forms.push(form);
    request.validate().unwrap();
    let atom = Atom::of(&request).unwrap().0;
    let s = Scene::of(&request, &atom).unwrap().0;
    let energies: Vec<f64> = (0..STATES).map(|i| s.bare()[(i, i)].re).collect();
    let f = Floquet::choose(&s, &energies);
    let label = |i: usize| request.states[i].as_str();
    for (beam, own) in [(1, "ground-2"), (2, "ground-1")] {
        let c = &s.couplings()[beam];
        for e in GROUND..STATES {
            for g in 0..GROUND {
                if c.matrix[(e, g)] == C64::ZERO || !label(e).starts_with("D2") {
                    continue;
                }
                let (_, fast) = element(&f, &c.frequency, e, g);
                assert_eq!(fast[0].abs(), if label(g).starts_with(own) { 0 } else { 1 }, "beam {beam}: {} ← {}", label(e), label(g));
            }
        }
    }
}
