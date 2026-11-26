use super::*;

#[test]
fn a_steady_state_s_kick_is_its_force_over_the_step_less_the_reference() {
    // n = 2, x = |0⟩ on four points of total weight τ: Δκ_i = −τ·Re G_i,00 + τ·∇V_ref,i.
    let tau = 0.3;
    let (mut sums, _) = Sums::new(1, 1, &Pattern::of(&[vec![0, 1]], 2));
    let x = [C64::real(2.0), C64::ZERO];
    for _ in 0..4 {
        sums.add(0.25 * tau, &[1.0], &[C64::ONE], &x);
    }
    let g = [vec![C64::real(1.5), C64::ONE, C64::ONE, C64::ZERO], vec![C64::real(-1.0); 4], vec![C64::ZERO; 4]];
    let (dk, _) = kick(&sums, &|i, _, _| &g[i], &[0.5, 0.0, 1.0], tau);
    assert!((dk[0] - tau * (-1.5 + 0.5)).abs() < 1e-15);
    assert!((dk[1] - tau).abs() < 1e-15);
    assert!((dk[2] - tau).abs() < 1e-15);
}
