use super::*;
use crate::testkit::{outcome, trajectory};
use motion_atom::Trap;
use motion_step::Fate;

#[test]
fn ground_block_keeps_the_coherences_and_normalizes() {
    // ψ = (a, b·i, 0, ..., c) on 10 states: the ground block a·a*, a·(bi)*, ... over |a|² + |b|².
    let mut psi = vec![C64::ZERO; 10];
    psi[0] = C64::real(0.6);
    psi[1] = C64::new(0.0, 0.3);
    psi[9] = C64::real(0.742_6);
    let g = ground_block(&psi).unwrap();
    assert_eq!(g.len(), GROUND * GROUND);
    let trace: f64 = (0..GROUND).map(|i| g[i * GROUND + i].re).sum();
    assert!((trace - 1.0).abs() < 1e-15);
    let w = 0.36 + 0.09;
    assert!((g[0].re - 0.36 / w).abs() < 1e-15);
    assert!(g[1].re.abs() < 1e-15 && (g[1].im + 0.18 / w).abs() < 1e-15, "a·(0.3i)* = −0.18i");
    assert_eq!(g[GROUND], g[1].conj());
    assert!(ground_block(&vec![C64::ZERO; 4]).is_err());
    assert!(ground_block(&vec![C64::ZERO; 10]).is_err());
}

#[test]
fn floors_from_the_photons_and_the_shortest_window() {
    let trap = Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [2.0, 1.0, 0.5] };
    let s = Schedule::new(&[0.0, 10.0], &trap, 1e-3);
    let runs = vec![(trajectory(0, s.end), outcome(Fate::Held, vec![], 0.0, 4, 100.0))];
    let f = floors(&runs, &s, 1e-3);
    assert_eq!(f.half_width, std::f64::consts::PI / 2.0);
    assert_eq!(f.t_sc, Scales::of(Some(25.0), [2.0, 1.0, 0.5], 1e-3).t_sc);
    let none = floors(&[(trajectory(0, s.end), outcome(Fate::Held, vec![], 0.0, 0, 0.0))], &s, 1e-3);
    assert_eq!(none.t_sc, 0.0);
}
