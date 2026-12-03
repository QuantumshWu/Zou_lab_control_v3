use motion_core::larger;
use super::*;
use crate::testing::scene;

/// The scenes the atom's checks run on: every light, the lone tweezer (π alone: the emission's fill), σ light beside
/// the tweezer's π, and the angled variants.
const SCENES: [&str; 8] = ["six-beam-3d", "tweezer", "two-level-rest", "standing-1d", "six-beam-3d~tilt20", "tweezer~tilt35", "travelling~ellip15", "six-beam-3d~tilt10~ellip20"];

fn product(a: &Mat, b: &Mat) -> Mat {
    Mat::mul(a, b).0
}

/// W(ω) = (ω/c)^{3/2} for ω > 0 and exactly zero at and below zero (spec §2.2).
#[test]
fn the_photon_weight_is_the_three_halves_power() {
    let omega = 2.4e9;
    let w = photon_weight(omega);
    assert!((w - (omega / SPEED_OF_LIGHT).powf(1.5)).abs() <= 4.0 * f64::EPSILON * w);
    assert_eq!(photon_weight(0.0), 0.0);
    assert_eq!(photon_weight(-3.0), 0.0);
    assert!(photon_weight(1e-300) >= 0.0);
}

/// The dipole basis (spec §2.1): every beam's X_l = Σ_q E_lq D_q and R_l = Σ_q (−1)^q E*_{l,−q} D_q to 1e-13 of its
/// largest, the reported residual within 1e-14; where the light spans every component, and where it does not (the lone
/// tweezer's π, filled from the emission), D is the same atom's: within 1e-9 of six beams' fit at the same tilt, or
/// the same to a phase per component (π light reads no turning about its axis).
#[test]
fn the_dipole_basis_reproduces_every_beam_and_fills_from_the_emission() {
    let whole: Vec<(f64, [Mat; 3])> = [0.0, 20.0, 35.0, 10.0]
        .iter()
        .map(|&t| {
            let name = if t == 0.0 { "six-beam-3d".to_string() } else { format!("six-beam-3d~tilt{t}") };
            (t, Atom::of(&scene(&name)).unwrap().0.dipoles)
        })
        .collect();
    for name in SCENES {
        let request = scene(name);
        let (atom, work) = Atom::of(&request).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(work.0 > 0.0);
        assert!(atom.dipole_residual <= 1e-14, "{name}: residual {:e}", atom.dipole_residual);
        for b in &request.beams {
            let [x, r] = dipole::rows_of(&b.field);
            let top = max_abs(&b.coupling).max(max_abs(&b.counter_coupling));
            for e in GROUND..STATES {
                for g in 0..GROUND {
                    let fx = (0..3).fold(C64::ZERO, |s, q| s + x[q] * atom.dipoles[q][(e, g)]);
                    let fr = (0..3).fold(C64::ZERO, |s, q| s + r[q] * atom.dipoles[q][(e, g)]);
                    assert!((fx - b.coupling[(e, g)]).abs() <= 1e-13 * top && (fr - b.counter_coupling[(e, g)]).abs() <= 1e-13 * top, "{name} {}", b.id);
                }
            }
        }
        let tilt: f64 = name.split('~').find_map(|v| v.strip_prefix("tilt")).map_or(0.0, |d| d.parse().unwrap());
        if let Some((_, d)) = whole.iter().find(|(t, _)| *t == tilt) {
            let top = (0..3).map(|q| max_abs(&d[q])).fold(0.0, larger);
            let off = (0..3).map(|q| atom.dipoles[q].data.iter().zip(&d[q].data).map(|(a, b)| (*a - *b).abs()).fold(0.0, larger)).fold(0.0, larger);
            let phased = (0..3).all(|q| {
                let (a, b) = (&atom.dipoles[q], &d[q]);
                let (i, _) = b.data.iter().enumerate().max_by(|x, y| x.1.abs().total_cmp(&y.1.abs())).unwrap();
                let phase = if a.data[i].abs() > 0.0 { b.data[i] / a.data[i] } else { C64::ONE };
                a.data.iter().zip(&b.data).all(|(x, y)| (*x * phase - *y).abs() <= 1e-9 * top)
            });
            eprintln!("{name}: residual {:.1e}, off the whole light's D {:.1e}, the same to a phase per q: {phased}", atom.dipole_residual, off / top);
            assert!(off <= 1e-9 * top || phased, "{name}: D off the whole light's by {:.1e}", off / top);
        }
    }
}

/// κ_C and the frame's map (spec §2.1, §2.2): Λ_a = κ_C Σ_q W_aq D_q† on every element to 1e-12 of its largest, W
/// unitary and `lab_map` (the lab components of the tweezer's field and back; π along z untilted), the model's misfit on the spanned directions within 1e-12; Λ·W(ω_eg) = C with ω_eg > 0 from H0 and the
/// frames.
#[test]
fn the_reduced_emission_is_the_dipole_on_the_lab_axes() {
    for name in SCENES {
        let request = scene(name);
        let atom = Atom::of(&request).unwrap().0;
        let (fit, _) = dipole::fit(&request, &(0..request.beams.len()).collect::<Vec<_>>()).unwrap();
        let (frame, _) = dipole::frame(&fit, &atom.reduced_emission).unwrap();
        eprintln!("{name}: κ_C {:.6e}, the frame's misfit {:.1e}, spanned {}", frame.kappa, frame.misfit, fit.spanned.len());
        assert!(frame.misfit <= 1e-12, "{name}: the frame's misfit {:e}", frame.misfit);
        assert_eq!(frame.kappa, atom.kappa_c);
        assert_eq!(&frame.w, atom.lab_map());
        // A field's lab components and back: E_a = Σ_q W_aq E_q, E_q = Σ_a W_aq* E_a; the tweezer's π field along the
        // lab z where the axis is not tilted.
        let w = atom.lab_map();
        let e_q = request.beams[0].field;
        let lab: [C64; 3] = std::array::from_fn(|a| (0..3).fold(C64::ZERO, |s, q| s + w[a][q] * e_q[q]));
        let back: [C64; 3] = std::array::from_fn(|q| (0..3).fold(C64::ZERO, |s, a| s + w[a][q].conj() * lab[a]));
        for q in 0..3 {
            assert!((back[q] - e_q[q]).abs() <= 1e-14 * e_q.iter().map(|z| z.abs()).fold(0.0, larger));
        }
        if !name.contains("tilt") && !name.contains("ellip") {
            let size = lab.iter().map(|z| z.abs()).fold(0.0, larger);
            assert!(lab[0].abs() <= 1e-12 * size && lab[1].abs() <= 1e-12 * size, "{name}: the tweezer's π along z: {lab:?}");
        }
        for a in 0..3 {
            for b in 0..3 {
                let inner = (0..3).fold(C64::ZERO, |s, q| s + frame.w[a][q] * frame.w[b][q].conj());
                assert!((inner - if a == b { C64::ONE } else { C64::ZERO }).abs() <= 1e-14, "{name}: W unitary");
            }
        }
        let top = (0..3).map(|a| max_abs(&atom.reduced_emission[a])).fold(0.0, larger);
        for a in 0..3 {
            for g in 0..GROUND {
                for e in GROUND..STATES {
                    let model = (0..3).fold(C64::ZERO, |s, q| s + frame.w[a][q] * atom.dipoles[q][(e, g)].conj()) * atom.kappa_c;
                    assert!((model - atom.reduced_emission[a][(g, e)]).abs() <= 1e-12 * top, "{name}: Λ_{a}[{g}, {e}]");
                    let omega = atom.transition_frequencies[(g, e)];
                    assert!(omega > 0.0);
                    let c = request.emission[a][(g, e)];
                    assert!((atom.reduced_emission[a][(g, e)] * photon_weight(omega) - c).abs() <= 1e-15 * c.abs());
                }
            }
        }
    }
}

/// The outside polarizability (spec §2.1): the scenes' scalar forms O(E) = o·|E|² give α_âb = o·δ_âb on the ground
/// block, on any tilt of the quantization axis.
#[test]
fn a_scalar_outside_form_is_a_scalar_polarizability() {
    for name in ["tweezer", "six-beam-3d~tilt20"] {
        let request = scene(name);
        let atom = Atom::of(&request).unwrap().0;
        let o = request.outside_forms[0].matrices[0][(0, 0)].re;
        for a in 0..3 {
            for b in 0..3 {
                let m = &atom.outside_polarizability[a][b];
                assert_eq!((m.rows, m.cols), (GROUND, GROUND));
                for i in 0..GROUND {
                    for j in 0..GROUND {
                        let expected = if a == b && i == j { o } else { 0.0 };
                        assert!((m[(i, j)] - C64::real(expected)).abs() <= 1e-14 * o.abs(), "{name} α[{a}][{b}]");
                    }
                }
            }
        }
    }
}

/// The symmetry basis (spec §2.1): [X, D_q] = q D_q to 1e-12 of D_q's largest, tr X = 0, X's eigenvalues within 1e-12
/// of integers, the basis unitary, every D_q Δm = q in it; B lies along the quantization axis, so H0 commutes with X.
#[test]
fn the_symmetry_basis_is_the_angular_momentum_along_the_axis() {
    for name in SCENES {
        let atom = Atom::of(&scene(name)).unwrap().0;
        let s = &atom.symmetry;
        let x = &s.generator;
        let trace: f64 = (0..STATES).map(|i| x[(i, i)].re).sum();
        assert!(trace.abs() <= 1e-12, "{name}: tr X {trace:e}");
        for q in 0..3 {
            let d = &atom.dipoles[q];
            let mut c = product(x, d);
            c.add_scaled(C64::real(-1.0), &product(d, x));
            c.add_scaled(C64::real(-(q as f64 - 1.0)), d);
            assert!(max_abs(&c) <= 1e-12 * max_abs(d), "{name}: [X, D_{}] off by {:e}", q as i32 - 1, max_abs(&c) / max_abs(d));
        }
        let off_integer = s.m.iter().map(|m| (m - m.round()).abs()).fold(0.0, larger);
        assert!(off_integer <= 1e-12, "{name}: m off the integers {off_integer:e}");
        let u = &s.basis;
        let mut unitary = Mat::adjoint_mul(u, u).0;
        unitary.add_scaled(C64::real(-1.0), &Mat::identity(STATES));
        assert!(max_abs(&unitary) <= 1e-12, "{name}: the basis unitary");
        for q in 0..3 {
            let t = product(&u.adjoint(), &product(&atom.dipoles[q], u));
            let top = max_abs(&t);
            for i in 0..STATES {
                for j in 0..STATES {
                    if (s.m[i] - s.m[j] - (q as f64 - 1.0)).abs() > 0.5 {
                        assert!(t[(i, j)].abs() <= 1e-12 * top, "{name}: D_{} off Δm = q", q as i32 - 1);
                    }
                }
            }
        }
        let (commutator, _) = commute_diagonal(x, &atom.energies);
        eprintln!("{name}: |[X, H0]| ≤ {:.1e} rad/µs, m off the integers {off_integer:.1e}", max_abs(&commutator));
        assert!(max_abs(&commutator) <= 1e-6, "{name}: B ∥ the axis, [X, H0] {:e}", max_abs(&commutator));
    }
}

/// The clusters (spec §2.1): they partition the excited states, each on one line, every pair's cross share at or below
/// the population target; and they do not change when a degenerate pair of excited states is turned by a general
/// unitary -- an angle 0.7 rad and a phase 0.4 rad, no exchange and no phase alone -- (the basis-free share), every share
/// within the rounding of its products on the target's scale.
#[test]
fn the_clusters_partition_the_excited_states_by_their_basis_free_share() {
    for name in SCENES {
        let request = scene(name);
        let atom = Atom::of(&request).unwrap().0;
        let mut seen: Vec<usize> = atom.clusters.iter().flat_map(|c| c.states.iter().copied()).collect();
        seen.sort_unstable();
        assert_eq!(seen, (GROUND..STATES).collect::<Vec<_>>(), "{name}: a partition of the excited states");
        for c in &atom.clusters {
            assert!(c.states.iter().all(|&s| atom.states[s].manifold == c.line), "{name}: one line a cluster");
        }
        let (_, shares, _) = clusters::clusters(&request, &atom.states, &atom.energies).unwrap();
        assert!(shares.iter().all(|s| s.2 <= motion_core::units::POPULATION_TARGET), "{name}: a share above the target");
        let labels: Vec<Vec<&str>> = atom.clusters.iter().map(|c| c.states.iter().map(|&s| request.states[s].as_str()).collect()).collect();
        eprintln!("{name}: {} clusters, the largest cross share {:.2e}: {labels:?}", atom.clusters.len(), shares.iter().map(|s| s.2).fold(0.0, larger));
    }
    let mut r = scene("six-beam-3d");
    let (i, j) = (r.states.iter().position(|s| s == "D2-3--2").unwrap(), r.states.iter().position(|s| s == "D2-3-2").unwrap());
    let mean = 0.5 * (r.hamiltonian[(i, i)].re + r.hamiltonian[(j, j)].re);
    r.hamiltonian[(i, i)] = C64::real(mean);
    r.hamiltonian[(j, j)] = C64::real(mean);
    let (theta, phi) = (0.7f64, 0.4f64);
    let mut u = Mat::identity(STATES);
    u[(i, i)] = C64::real(theta.cos());
    u[(j, j)] = C64::real(theta.cos());
    u[(i, j)] = C64::cis(phi) * (-theta.sin());
    u[(j, i)] = C64::cis(-phi) * theta.sin();
    let turn = |m: &Mat| product(&u.adjoint(), &product(m, &u));
    let mut turned = r.clone();
    for b in turned.beams.iter_mut() {
        b.coupling = turn(&b.coupling);
        b.counter_coupling = turn(&b.counter_coupling);
    }
    let levels = r.levels().unwrap();
    let energies: Vec<f64> = (0..STATES).map(|s| r.hamiltonian[(s, s)].re).collect();
    let (c0, s0, _) = clusters::clusters(&r, &levels, &energies).unwrap();
    let (c1, s1, _) = clusters::clusters(&turned, &levels, &energies).unwrap();
    assert_eq!(c0, c1, "the clusters under a turn of a degenerate pair");
    assert_eq!(s0.len(), s1.len());
    for (a, b) in s0.iter().zip(&s1) {
        // Within the rounding of the shares' 32² products on the scale where they decide (the target, or the share).
        let scale = a.2.max(b.2).max(motion_core::units::POPULATION_TARGET);
        assert!((a.2 - b.2).abs() <= motion_core::units::rounding(STATES * STATES) * scale, "the shares under a turn: {a:?} {b:?}");
    }
}

/// `Atom::of` refuses an emission element at a photon frequency that is not positive (W = 0 cannot carry it): every
/// frame at zero puts the excited states below the ground states.
#[test]
fn an_emission_at_no_photon_frequency_is_refused() {
    let mut r = scene("tweezer");
    r.frame_frequencies_mhz = vec![0.0; STATES];
    let e = Atom::of(&r).unwrap_err();
    assert!(e.contains("photon frequency"), "{e}");
}
