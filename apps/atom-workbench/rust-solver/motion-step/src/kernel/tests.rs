use super::*;

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn real(m: [[f64; 3]; 3]) -> Vec<C64> {
    m.iter().flatten().map(|&x| c(x, 0.0)).collect()
}

/// A three-state block with decay and one coupling slot (x' = −i(G₀ + P·e^{−iνs}G₁)x).
struct Case {
    blocks: Vec<Vec<usize>>,
    g0: Vec<C64>,
    g1: Vec<C64>,
    nu: f64,
    p: C64,
    grads: [[Vec<C64>; 3]; 2],
    x0: Vec<C64>,
    tau: f64,
}

fn case() -> Case {
    let g0 = vec![c(0.0, 0.0), c(0.5, 0.0), c(0.0, 0.0), c(0.5, 0.0), c(1.2, -0.4), c(0.3, 0.0), c(0.0, 0.0), c(0.3, 0.0), c(-0.8, -0.1)];
    let g1 = real([[0.0, 0.25, 0.1], [0.25, 0.0, 0.0], [0.1, 0.0, 0.0]]);
    let d0 = real([[0.3, 0.1, 0.0], [0.1, -0.2, 0.05], [0.0, 0.05, 0.1]]);
    let d1 = real([[0.0, 0.2, 0.0], [0.2, 0.0, 0.1], [0.0, 0.1, 0.0]]);
    let zero = vec![C64::ZERO; 9];
    Case {
        blocks: vec![vec![0, 1, 2]],
        g0,
        g1,
        nu: 2.0,
        p: C64::cis(0.3),
        grads: [[d0.clone(), d0.iter().map(|v| v.scale(0.5)).collect(), zero.clone()], [d1, zero.clone(), zero]],
        x0: vec![c(0.8, 0.1), c(0.3, -0.2), c(0.1, 0.4)],
        tau: 1.0,
    }
}

fn input<'a>(k: &'a Case, x0: &'a [C64], tau: f64, phase: C64, tol: f64) -> StepIn<'a> {
    StepIn {
        n: 3,
        blocks: &k.blocks,
        g0: &k.g0,
        gk: vec![(&k.g1[..], k.nu, phase)],
        grads: k.grads.iter().map(|g| [&g[0][..], &g[1][..], &g[2][..]]).collect(),
        tau,
        x0,
        tol,
    }
}

/// The kick over [a, b] from x(a) by RK4 on 40 000 steps and Simpson's rule on its grid: −Re Σ_q Σ ∂G_q[p][p']·
/// h_q(s)·x_p' x_p*/‖x‖², h_0 = 1, h_1 = P·e^{−iνs} (s from the step's start).
fn reference(k: &Case, xa: &[C64], a: f64, b: f64) -> [f64; 3] {
    let steps = 40_000;
    let h = (b - a) / steps as f64;
    let gen = |s: f64| -> Vec<C64> { (0..9).map(|e| k.g0[e] + k.p * C64::cis(-k.nu * s) * k.g1[e]).collect() };
    let rhs = |s: f64, x: &[C64]| -> Vec<C64> {
        let g = gen(s);
        (0..3).map(|r| (0..3).fold(C64::ZERO, |acc, q| acc + g[r * 3 + q] * x[q]) * c(0.0, -1.0)).collect()
    };
    let integrand = |s: f64, x: &[C64]| -> [f64; 3] {
        let norm: f64 = x.iter().map(|v| v.norm_sqr()).sum();
        let hs = [C64::ONE, k.p * C64::cis(-k.nu * s)];
        std::array::from_fn(|ax| {
            let mut f = 0.0;
            for q in 0..2 {
                for p in 0..3 {
                    for pp in 0..3 {
                        f -= (k.grads[q][ax][p * 3 + pp] * hs[q] * x[pp] * x[p].conj()).re / norm;
                    }
                }
            }
            f
        })
    };
    let mut x = xa.to_vec();
    let mut kick = [0.0; 3];
    for i in 0..=steps {
        let s = a + i as f64 * h;
        let w = if i == 0 || i == steps { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
        let f = integrand(s, &x);
        for ax in 0..3 {
            kick[ax] += w * h / 3.0 * f[ax];
        }
        if i == steps {
            break;
        }
        let add = |x: &[C64], d: &[C64], f: f64| -> Vec<C64> { x.iter().zip(d).map(|(a, b)| *a + b.scale(f)).collect() };
        let k1 = rhs(s, &x);
        let k2 = rhs(s + h / 2.0, &add(&x, &k1, h / 2.0));
        let k3 = rhs(s + h / 2.0, &add(&x, &k2, h / 2.0));
        let k4 = rhs(s + h, &add(&x, &k3, h));
        for j in 0..3 {
            x[j] += (k1[j] + k2[j].scale(2.0) + k3[j].scale(2.0) + k4[j]).scale(h / 6.0);
        }
    }
    kick
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

/// The pieces before and after a jump summed from the step's nodes by partial weights (`prefix_sums`, `remainder`):
/// their kicks against RK4's at least 20 times within the tolerance the step books for them (FINAL §2.10, b
/// relative): here 10⁻¹⁰–10⁻⁷ against b·|kick| ≥ 8·10⁻⁶ -- the measured ground for booking them at b (a proven
/// bound, FINAL §5 item 9, is 10⁴–10⁶ times the truth; branch release/v4-8state-ib21-trial).
#[test]
fn the_pieces_kicks_are_within_the_booked_tolerance() {
    let k = case();
    let x_new = vec![c(0.2, 0.0), c(0.9, 0.1), c(0.0, -0.1)];
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let inp = input(&k, &k.x0, k.tau, k.p, tol);
    let mut kern = Kernel::default();
    kern.run(&inp);
    assert!(take_kernel_failure().is_none());
    assert!(kern.filon.is_empty());
    for sstar in [0.13, 0.43, 0.87] {
        assert!(kern.prefix_sums(&inp, sstar));
        let truth = reference(&k, &k.x0, 0.0, sstar);
        let err = distance(kern.kick, truth);
        assert!(err <= 0.05 * tol * distance(kern.kick, [0.0; 3]), "prefix {sstar}: {err:e}");
        let xk: Vec<C64> = x_new.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * sstar)).collect();
        assert!(kern.remainder(&inp, sstar, &xk).is_some());
        let truth = reference(&k, &x_new, sstar, k.tau);
        let err = distance(kern.kick, truth);
        assert!(err <= 0.05 * tol * distance(kern.kick, [0.0; 3]), "remainder {sstar}: {err:e}");
    }
}
