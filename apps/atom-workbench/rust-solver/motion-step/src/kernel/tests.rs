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

/// The pieces before and after a jump read from the one walk (`sums_on` on [0, s*]; `restart` from a new state at s*,
/// then `sums_on` on [s*, τ]): their kicks against RK4's at least 20 times within the tolerance the step books for
/// them (FINAL §2.10, b relative): here 10⁻¹⁰–10⁻⁷ against b·|kick| ≥ 8·10⁻⁶ (a proven bound, FINAL §5 item 9, is
/// 10⁴–10⁶ times the truth; branch release/v4-8state-ib21-trial); and within what the step books for each (the rule's
/// own bound at its points, `booked_on`).
#[test]
fn the_pieces_kicks_are_within_the_booked_tolerance() {
    let k = case();
    let x_new = vec![c(0.2, 0.0), c(0.9, 0.1), c(0.0, -0.1)];
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let inp = input(&k, &k.x0, k.tau, k.p, tol);
    let mut kern = Kernel::default();
    for sstar in [0.13, 0.43, 0.87] {
        kern.run(&inp);
        assert!(take_kernel_failure().is_none());
        assert!(kern.filon.is_empty());
        kern.sums_on(&inp, 0.0, sstar);
        let truth = reference(&k, &k.x0, 0.0, sstar);
        let err = distance(kern.kick, truth);
        assert!(err <= 0.05 * tol * distance(kern.kick, [0.0; 3]), "before {sstar}: {err:e}");
        let booked = booked_on(&mut kern, &inp, sstar, true) * kern.force * sstar;
        assert!(err <= booked, "before {sstar}: {err:e} over the account {booked:e}");
        let xk: Vec<C64> = x_new.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * sstar)).collect();
        kern.restart(&inp, sstar, &xk);
        kern.sums_on(&inp, sstar, k.tau);
        let truth = reference(&k, &x_new, sstar, k.tau);
        let err = distance(kern.kick, truth);
        assert!(err <= 0.05 * tol * distance(kern.kick, [0.0; 3]), "after {sstar}: {err:e}");
        let booked = booked_on(&mut kern, &inp, k.tau, false) * kern.force * (k.tau - sstar);
        assert!(err <= booked, "after {sstar}: {err:e} over the account {booked:e}");
    }
}

/// No term in the table (no coupling slot): y is constant, the walk lays no nodes and each piece's own rule is laid on
/// it when it is read (`on_piece`). The pieces before and after a jump against RK4's kick within the same share of the
/// booked tolerance, and the law at s* from the store against RK4's state.
#[test]
fn a_step_with_no_term_reads_each_piece_on_its_own_rule() {
    let mut k = case();
    k.p = C64::ZERO;
    let x_new = vec![c(0.2, 0.0), c(0.9, 0.1), c(0.0, -0.1)];
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let mut inp = input(&k, &k.x0, k.tau, k.p, tol);
    inp.gk.clear();
    inp.grads.truncate(1);
    let mut kern = Kernel::default();
    for sstar in [0.13, 0.43, 0.87] {
        kern.run(&inp);
        assert!(take_kernel_failure().is_none());
        assert!(kern.terms.is_empty() && kern.node_s.len() == 2);
        let mut x = Vec::new();
        let ln = kern.x_at(&inp, sstar, &mut x);
        let norm0: f64 = k.x0.iter().map(|v| v.norm_sqr()).sum();
        let norm: f64 = x.iter().map(|v| v.norm_sqr()).sum();
        assert!((ln - (norm / norm0).ln()).abs() < 1e-13);
        kern.sums_on(&inp, 0.0, sstar);
        let truth = reference(&k, &k.x0, 0.0, sstar);
        let err = distance(kern.kick, truth);
        assert!(err <= 0.05 * tol * distance(kern.kick, [0.0; 3]), "before {sstar}: {err:e}");
        let booked = booked_on(&mut kern, &inp, sstar, true) * kern.force * sstar;
        assert!(err <= booked, "before {sstar}: {err:e} over the account {booked:e}");
        let xk: Vec<C64> = x_new.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * sstar)).collect();
        // The restart's counted work is its own, whatever this thread's kernel restarted last (another step's, or
        // another model's in a batch).
        kern.restart_units = 12345;
        kern.take_spent();
        kern.restart(&inp, sstar, &xk);
        assert_eq!(kern.restart_units, 2);
        // and its work is counted on the blocks' pairs, taken once
        assert_eq!(kern.take_spent(), motion_core::COMPLEX * (2 * kern.lay.npp) as f64);
        assert_eq!(kern.take_spent(), 0.0);
        kern.sums_on(&inp, sstar, k.tau);
        let truth = reference(&k, &x_new, sstar, k.tau);
        let err = distance(kern.kick, truth);
        assert!(err <= 0.05 * tol * distance(kern.kick, [0.0; 3]), "after {sstar}: {err:e}");
        let booked = booked_on(&mut kern, &inp, k.tau, false) * kern.force * (k.tau - sstar);
        assert!(err <= booked, "after {sstar}: {err:e} over the account {booked:e}");
    }
}

/// More small entries than the walk once held (a fixed 32; on 12-03 a tilt2 trajectory had 54 and its solve stopped
/// on the assertion): eight states in one block on a nearly flat G₀, one coupling slot at ν = 0, so all 64 pairs are
/// small entries. The step walks, and its kick on [0, s*] is RK4's within the booked tolerance.
#[test]
fn a_step_with_more_than_thirty_two_small_entries_walks() {
    let n = 8;
    let at = |e: usize| (e / n, e % n);
    let g0: Vec<C64> = (0..n * n).map(|e| if at(e).0 == at(e).1 { c(1e-4 * at(e).0 as f64, -0.05) } else { C64::ZERO }).collect();
    let g1: Vec<C64> = (0..n * n).map(|e| c(0.1 + 0.03 * ((at(e).0 + at(e).1) % 5) as f64, 0.0)).collect();
    let d: Vec<C64> = (0..n * n).map(|e| c(0.02 * ((at(e).0 * at(e).1) % 3) as f64 + if at(e).0 == at(e).1 { 0.1 } else { 0.0 }, 0.0)).collect();
    let zero = vec![C64::ZERO; n * n];
    let blocks = vec![(0..n).collect::<Vec<usize>>()];
    let x0: Vec<C64> = (0..n).map(|j| c(0.2 + 0.05 * j as f64, 0.03 * j as f64)).collect();
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let inp = StepIn {
        n,
        blocks: &blocks,
        g0: &g0,
        gk: vec![(&g1[..], 0.0, C64::ONE)],
        grads: vec![[&d[..], &zero[..], &zero[..]], [&d[..], &zero[..], &zero[..]]],
        tau: 1.0,
        x0: &x0,
        tol,
    };
    let mut kern = Kernel::default();
    kern.run(&inp);
    assert!(take_kernel_failure().is_none());
    assert!(kern.small.len() > 32, "{} small entries", kern.small.len());
    // RK4 on x' = −i(G₀ + G₁)x and Simpson on −Re Σ_q x*·∂G_q·x/‖x‖² along x̂ (both slots' gradient d, h_q = 1).
    let g: Vec<C64> = (0..n * n).map(|e| g0[e] + g1[e]).collect();
    let rhs = |x: &[C64]| -> Vec<C64> { (0..n).map(|r| (0..n).fold(C64::ZERO, |a, q| a + g[r * n + q] * x[q]) * c(0.0, -1.0)).collect() };
    let force = |x: &[C64]| -> f64 {
        let norm: f64 = x.iter().map(|v| v.norm_sqr()).sum();
        -2.0 * (0..n).map(|p| (0..n).map(|q| (d[p * n + q] * x[q] * x[p].conj()).re).sum::<f64>()).sum::<f64>() / norm
    };
    for sstar in [0.3, 0.8] {
        kern.sums_on(&inp, 0.0, sstar);
        let steps = 20_000;
        let h = sstar / steps as f64;
        let (mut x, mut truth) = (x0.clone(), 0.0);
        for i in 0..=steps {
            truth += h / 3.0 * force(&x) * if i == 0 || i == steps { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
            if i == steps {
                break;
            }
            let add = |x: &[C64], k: &[C64], f: f64| -> Vec<C64> { x.iter().zip(k).map(|(a, b)| *a + b.scale(f)).collect() };
            let k1 = rhs(&x);
            let k2 = rhs(&add(&x, &k1, h / 2.0));
            let k3 = rhs(&add(&x, &k2, h / 2.0));
            let k4 = rhs(&add(&x, &k3, h));
            for j in 0..n {
                x[j] += (k1[j] + k2[j].scale(2.0) + k3[j].scale(2.0) + k4[j]).scale(h / 6.0);
            }
        }
        let err = (kern.kick[0] - truth).abs();
        assert!(err <= tol * truth.abs(), "s* {sstar}: kick {} against {truth}, {err:e}", kern.kick[0]);
        assert!(kern.kick[1] == 0.0 && kern.kick[2] == 0.0);
    }
}

/// A generic step for the tests below: n states in `blocks` (any order of the model's states), G₀ and the slots'
/// G_k inside the blocks, their gradients; x' = −i(G₀ + Σ_k P_k e^{−iν_k s}G_k)x.
struct Gen {
    n: usize,
    blocks: Vec<Vec<usize>>,
    g0: Vec<C64>,
    gk: Vec<(Vec<C64>, f64, C64)>,
    grads: Vec<[Vec<C64>; 3]>,
    tau: f64,
}

impl Gen {
    fn input<'a>(&'a self, x0: &'a [C64], tol: f64) -> StepIn<'a> {
        StepIn {
            n: self.n,
            blocks: &self.blocks,
            g0: &self.g0,
            gk: self.gk.iter().map(|(g, nu, p)| (&g[..], *nu, *p)).collect(),
            grads: self.grads.iter().map(|g| [&g[0][..], &g[1][..], &g[2][..]]).collect(),
            tau: self.tau,
            x0,
            tol,
        }
    }

    /// From x(a) to b by RK4 on `steps` steps (even) and Simpson's rule on its grid: the kick, x(b), ln N(b)/N(a), and
    /// the force's own size over the piece ∫‖f‖ ds (no cancellation: the scale of the account's ∫ε ds for the kick).
    fn rk4(&self, xa: &[C64], a: f64, b: f64, steps: usize) -> ([f64; 3], Vec<C64>, f64, f64) {
        let n = self.n;
        let h = (b - a) / steps as f64;
        let slot = |q: usize, s: f64| if q == 0 { C64::ONE } else { self.gk[q - 1].2 * C64::cis(-self.gk[q - 1].1 * s) };
        let gen = |s: f64| -> Vec<C64> {
            let mut g = self.g0.clone();
            for (q, (gq, _, _)) in self.gk.iter().enumerate() {
                let f = slot(q + 1, s);
                for e in 0..n * n {
                    g[e] += f * gq[e];
                }
            }
            g
        };
        let rhs = |g: &[C64], x: &[C64]| -> Vec<C64> { (0..n).map(|r| (0..n).fold(C64::ZERO, |acc, q| acc + g[r * n + q] * x[q]) * c(0.0, -1.0)).collect() };
        let integrand = |s: f64, x: &[C64]| -> [f64; 3] {
            let norm: f64 = x.iter().map(|v| v.norm_sqr()).sum();
            std::array::from_fn(|ax| {
                let mut f = 0.0;
                for (q, gr) in self.grads.iter().enumerate() {
                    let hq = slot(q, s);
                    for p in 0..n {
                        for pp in 0..n {
                            f -= (gr[ax][p * n + pp] * hq * x[pp] * x[p].conj()).re / norm;
                        }
                    }
                }
                f
            })
        };
        let n_a: f64 = xa.iter().map(|v| v.norm_sqr()).sum();
        let mut x = xa.to_vec();
        let mut kick = [0.0; 3];
        let mut size = 0.0;
        let add = |x: &[C64], d: &[C64], f: f64| -> Vec<C64> { x.iter().zip(d).map(|(a, b)| *a + b.scale(f)).collect() };
        for i in 0..=steps {
            let s = a + i as f64 * h;
            let w = if i == 0 || i == steps { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
            let f = integrand(s, &x);
            for ax in 0..3 {
                kick[ax] += w * h / 3.0 * f[ax];
            }
            size += w * h / 3.0 * distance(f, [0.0; 3]);
            if i == steps {
                break;
            }
            let (g0, g1, g2) = (gen(s), gen(s + h / 2.0), gen(s + h));
            let k1 = rhs(&g0, &x);
            let k2 = rhs(&g1, &add(&x, &k1, h / 2.0));
            let k3 = rhs(&g1, &add(&x, &k2, h / 2.0));
            let k4 = rhs(&g2, &add(&x, &k3, h));
            for j in 0..n {
                x[j] += (k1[j] + k2[j].scale(2.0) + k3[j].scale(2.0) + k4[j]).scale(h / 6.0);
            }
        }
        let n_b: f64 = x.iter().map(|v| v.norm_sqr()).sum();
        (kick, x, (n_b / n_a).ln(), size)
    }
}

/// What the step books for a piece [s_from, se] of the store as it stands, as a rate in the kick's unit: the pairs off
/// the kick, what left the generator times e^{−ln N/2} at the piece's end (N falls, so its largest), the rule's own
/// bound at its points (`Kernel::rule`), and the walk's rest, the first piece's or after a jump's (`step.rs`).
fn booked_on(kern: &mut Kernel, inp: &StepIn, se: f64, first: bool) -> f64 {
    let rest = if first { kern.walk_err } else { kern.rem_err };
    let mut x = Vec::new();
    let ln = kern.x_at(inp, se, &mut x);
    kern.booked + kern.off_booked * (-0.5 * ln).exp() + kern.rule + rest
}

/// A deterministic stream of numbers in [−1/2, 1/2).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
    fn c(&mut self, scale: f64) -> C64 {
        c(scale * self.next(), scale * self.next())
    }
}

/// A matrix with random entries inside the blocks (zero across them); Hermitian when asked, plus −iγ on the diagonal.
fn blocked(n: usize, blocks: &[Vec<usize>], rnd: &mut Lcg, scale: f64, hermitian: bool, decay: f64) -> Vec<C64> {
    let mut g = vec![C64::ZERO; n * n];
    for b in blocks {
        for (i, &p) in b.iter().enumerate() {
            for &q in &b[i..] {
                let z = rnd.c(scale);
                if p == q {
                    g[p * n + p] = if hermitian { c(z.re, -decay * (0.5 + rnd.next().abs())) } else { z };
                } else {
                    g[p * n + q] = z;
                    g[q * n + p] = if hermitian { z.conj() } else { rnd.c(scale) };
                }
            }
        }
    }
    g
}

/// The kernel's state x̃ (block centres out) in the step's frame, x = x̃·e^{−ics}.
fn to_step(kern: &Kernel, x: &[C64], s: f64) -> Vec<C64> {
    x.iter().enumerate().map(|(p, v)| *v * C64::cis(-kern.centre[p] * s)).collect()
}

fn rel(a: &[C64], b: &[C64]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sqr()).sum();
    let r: f64 = b.iter().map(|y| y.norm_sqr()).sum();
    (d / r).sqrt()
}

/// One path for any layout: ten states in blocks of five, two and three taken out of order (dense, no padding), ten
/// coupling slots (eleven summed slots: beyond the eight the walk once held), two jumps. Each piece's kick against
/// RK4 within what the step books for the piece times the kick's unit on it (`force_scale` times its length); the state and the law at its end (the dense output, a partial gap)
/// within b.
#[test]
fn any_blocks_and_slots_and_two_jumps_take_the_one_walk() {
    let n = 10;
    let blocks = vec![vec![0, 3, 5, 7, 9], vec![1, 2], vec![4, 6, 8]];
    let mut rnd = Lcg(7);
    let g0 = blocked(n, &blocks, &mut rnd, 1.5, true, 0.2);
    let gk: Vec<(Vec<C64>, f64, C64)> = (0..10).map(|k| (blocked(n, &blocks, &mut rnd, 0.12, false, 0.0), 0.4 + 0.7 * k as f64, C64::cis(0.37 * k as f64))).collect();
    let grads: Vec<[Vec<C64>; 3]> = (0..11).map(|_| std::array::from_fn(|_| blocked(n, &blocks, &mut rnd, 0.3, false, 0.0))).collect();
    let g = Gen { n, blocks, g0, gk, grads, tau: 1.0 };
    let x0: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let inp = g.input(&x0, tol);
    let mut kern = Kernel::default();
    kern.run(&inp);
    assert!(take_kernel_failure().is_none());
    assert_eq!(kern.lay.ns, n);
    let size = |k: [f64; 3]| distance(k, [0.0; 3]);
    let steps = 20_000;
    // the first piece [0, s1]
    let (s1, s2) = (0.31, 0.74);
    kern.sums_on(&inp, 0.0, s1);
    let (truth, x_s1, law1, _) = g.rk4(&x0, 0.0, s1, steps);
    let err = distance(kern.kick, truth);
    let booked = booked_on(&mut kern, &inp, s1, true);
    eprintln!("pairs {} on the nodes {} booked {:.2e}", kern.pairs.len(), kern.kept.len(), kern.booked);
    eprintln!("piece 1: kick error {:.2e} of {:.2e}, booked {booked:.2e} of {:.2e}", err, size(truth), kern.force * s1);
    assert!(err <= booked * kern.force * s1, "piece 1: {err:e}");
    let mut x = Vec::new();
    let ln = kern.x_at(&inp, s1, &mut x);
    eprintln!("state at s1 {:.2e}, law {:.2e}, walk's rest {:.2e}", rel(&to_step(&kern, &x, s1), &x_s1), (ln - law1).abs(), kern.walk_err);
    assert!(rel(&to_step(&kern, &x, s1), &x_s1) < tol && (ln - law1).abs() < tol, "state at s1 {:e}, law {ln} against {law1}", rel(&to_step(&kern, &x, s1), &x_s1));
    // a jump at s1 to a new state; the piece [s1, s2]
    let x1: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    let xk: Vec<C64> = x1.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * s1)).collect();
    kern.restart(&inp, s1, &xk);
    kern.sums_on(&inp, s1, s2);
    let (truth, x_s2, law2, _) = g.rk4(&x1, s1, s2, steps);
    let err = distance(kern.kick, truth);
    let booked = booked_on(&mut kern, &inp, s2, false);
    eprintln!("piece 2: kick error {:.2e} of {:.2e}, booked {booked:.2e} of {:.2e}", err, size(truth), kern.force * (s2 - s1));
    assert!(err <= booked * kern.force * (s2 - s1), "piece 2: {err:e}");
    let ln = kern.x_at(&inp, s2, &mut x);
    eprintln!("state at s2 {:.2e}, law {:.2e}, walk's rest {:.2e}", rel(&to_step(&kern, &x, s2), &x_s2), (ln - law2).abs(), kern.rem_err);
    assert!(rel(&to_step(&kern, &x, s2), &x_s2) < tol && (ln - law2).abs() < tol, "state at s2 {:e}, law {ln} against {law2}", rel(&to_step(&kern, &x, s2), &x_s2));
    // a second jump at s2; the piece [s2, τ]
    let x2: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    let xk: Vec<C64> = x2.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * s2)).collect();
    kern.restart(&inp, s2, &xk);
    kern.sums_on(&inp, s2, g.tau);
    let (truth, x_end, law3, _) = g.rk4(&x2, s2, g.tau, steps);
    let err = distance(kern.kick, truth);
    let booked = booked_on(&mut kern, &inp, g.tau, false);
    eprintln!("piece 3: kick error {:.2e} of {:.2e}, booked {booked:.2e} of {:.2e}", err, size(truth), kern.force * (g.tau - s2));
    assert!(err <= booked * kern.force * (g.tau - s2), "piece 3: {err:e}");
    let ln = kern.x_at(&inp, g.tau, &mut x);
    eprintln!("state at τ {:.2e}, law {:.2e}", rel(&to_step(&kern, &x, g.tau), &x_end), (ln - law3).abs());
    assert!(rel(&to_step(&kern, &x, g.tau), &x_end) < tol && (ln - law3).abs() < tol && (kern.law - law3).abs() < tol, "state at τ {:e}, law {ln} against {law3}", rel(&to_step(&kern, &x, g.tau), &x_end));
}

/// A block with no amplitude left off the walk (`step.rs`): eight states in blocks of three and five (F = 1 and F = 2),
/// x(0) wholly in the five. The walk on the five alone and the walk on both give the same kick, state and law on
/// [0, s1] -- to rounding where the rule takes the same points (the empty block adds zero to every sum) -- and an account
/// no larger (the full walk's bound on the empty block's pairs is gone); each kick within its own account against RK4
/// (the empty block's frequencies may ask the full walk for more points). A jump at
/// s1 into the three: the step lays the walk on both blocks from x(0) and restarts from there, the same calls as the
/// full walk's, so the piece [s1, τ] is the full walk's bit for bit.
#[test]
fn an_empty_block_left_off_the_walk_changes_nothing() {
    let n = 8;
    let blocks = vec![vec![0, 2, 4], vec![1, 3, 5, 6, 7]];
    let mut rnd = Lcg(11);
    let g0 = blocked(n, &blocks, &mut rnd, 1.5, true, 0.2);
    let gk: Vec<(Vec<C64>, f64, C64)> = (0..4).map(|k| (blocked(n, &blocks, &mut rnd, 0.12, false, 0.0), 0.4 + 0.7 * k as f64, C64::cis(0.37 * k as f64))).collect();
    let grads: Vec<[Vec<C64>; 3]> = (0..5).map(|_| std::array::from_fn(|_| blocked(n, &blocks, &mut rnd, 0.3, false, 0.0))).collect();
    let g = Gen { n, blocks, g0, gk, grads, tau: 1.0 };
    let mut x0: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    for &p in &g.blocks[0] {
        x0[p] = C64::ZERO;
    }
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let whole = g.input(&x0, tol);
    let occupied = vec![g.blocks[1].clone()];
    let part = StepIn { blocks: &occupied, ..g.input(&x0, tol) };
    let (mut kw, mut kp) = (Kernel::default(), Kernel::default());
    kw.run(&whole);
    kp.run(&part);
    assert!(take_kernel_failure().is_none());
    let s1 = 0.43;
    kw.sums_on(&whole, 0.0, s1);
    kp.sums_on(&part, 0.0, s1);
    let (bw, bp) = (booked_on(&mut kw, &whole, s1, true), booked_on(&mut kp, &part, s1, true));
    let (mut xw, mut xp) = (Vec::new(), Vec::new());
    let (lw, lp) = (kw.x_at(&whole, s1, &mut xw), kp.x_at(&part, s1, &mut xp));
    let (xw, xp) = (to_step(&kw, &xw, s1), to_step(&kp, &xp, s1));
    let dk = distance(kw.kick, kp.kick) / distance(kw.kick, [0.0; 3]);
    eprintln!("points {} / {}; kick {dk:.2e}, state {:.2e}, law {:.2e}, account {bw:.3e} / {bp:.3e}", kw.points, kp.points, rel(&xp, &xw), (lw - lp).abs());
    for k in [&kw, &kp] {
        eprintln!("  booked {:.3e} off {:.3e} rule {:.3e} walk {:.3e} pairs {} kept {}", k.booked, k.off_booked, k.rule, k.walk_err, k.pairs.len(), k.kept.len());
    }
    for &p in &g.blocks[0] {
        assert!(xp[p] == C64::ZERO, "the empty block took amplitude at {p}");
    }
    // the account may be the smaller: the full walk books a bound on the empty block's pairs (they carry no state, so
    // their share of the kick is exactly zero); left off the walk they are not booked. Either account holds against RK4.
    if kw.points == kp.points {
        let round = 1e-12;
        assert!(dk < round && rel(&xp, &xw) < round && (lw - lp).abs() < round, "same points, not the same step");
        assert!(bp <= bw * (1.0 + round), "the account grew: {bp:e} against {bw:e}");
    }
    let (truth, x_s1, law1, _) = g.rk4(&x0, 0.0, s1, 20_000);
    for (name, kern, b, x, l) in [("whole", &kw, bw, &xw, lw), ("part", &kp, bp, &xp, lp)] {
        let err = distance(kern.kick, truth);
        eprintln!("{name}: kick error {err:.2e}, booked {:.2e}", b * kern.force * s1);
        assert!(err <= b * kern.force * s1, "{name}: kick {err:e}");
        assert!(rel(x, &x_s1) < tol && (l - law1).abs() < tol, "{name}: state {:e}", rel(x, &x_s1));
    }
    // a jump at s1 into the empty block: the walk laid on both blocks from x(0), as in `step.rs`, then the restart
    let x1: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    kp.run(&whole);
    for kern in [&mut kw, &mut kp] {
        let xk: Vec<C64> = x1.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * s1)).collect();
        kern.restart(&whole, s1, &xk);
        kern.sums_on(&whole, s1, g.tau);
    }
    let (mut xw, mut xp) = (Vec::new(), Vec::new());
    let (lw, lp) = (kw.x_at(&whole, g.tau, &mut xw), kp.x_at(&whole, g.tau, &mut xp));
    assert!(kw.kick == kp.kick && xw == xp && lw == lp && kw.law == kp.law, "after the jump the step is not the full walk's");
    assert!(booked_on(&mut kw, &whole, g.tau, false) == booked_on(&mut kp, &whole, g.tau, false));
}

/// The walk again after a jump, both ways (`restart`): the carry of the new state over the step's store, and the walk
/// laid again on [s_a, τ] on the allocation's rule taken to the piece (`relay`, `piece_rule`). Early, middle and late
/// jumps on the ten-state step of `any_blocks_and_slots_and_two_jumps_take_the_one_walk`: each way's kick on [s_a, τ]
/// against RK4 within its own account times the kick's unit on the piece, the two within the sum of their accounts;
/// the state and the law at τ within b. The choice `restart` makes is printed beside the two counted works.
#[test]
fn the_walk_after_a_jump_carried_or_laid_again_holds_its_account() {
    let n = 10;
    let blocks = vec![vec![0, 3, 5, 7, 9], vec![1, 2], vec![4, 6, 8]];
    let mut rnd = Lcg(7);
    let g0 = blocked(n, &blocks, &mut rnd, 1.5, true, 0.2);
    let gk: Vec<(Vec<C64>, f64, C64)> = (0..10).map(|k| (blocked(n, &blocks, &mut rnd, 0.12, false, 0.0), 0.4 + 0.7 * k as f64, C64::cis(0.37 * k as f64))).collect();
    let grads: Vec<[Vec<C64>; 3]> = (0..11).map(|_| std::array::from_fn(|_| blocked(n, &blocks, &mut rnd, 0.3, false, 0.0))).collect();
    let g = Gen { n, blocks, g0, gk, grads, tau: 1.0 };
    let x0: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let inp = g.input(&x0, tol);
    let mut kern = Kernel::default();
    for sa in [0.12, 0.5, 0.88] {
        let x1: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
        let len = g.tau - sa;
        let (truth, x_end, law, _) = g.rk4(&x1, sa, g.tau, 20_000);
        let mut out = Vec::new();
        for relay in [false, true] {
            kern.run(&inp);
            assert!(take_kernel_failure().is_none());
            let m_step = kern.points;
            let xk: Vec<C64> = x1.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * sa)).collect();
            let mut floor = f64::NEG_INFINITY;
            loop {
                if relay {
                    let (m, rule) = kern.piece_rule(len, g.tau);
                    kern.relay(&inp, sa, &xk, m, rule);
                } else {
                    kern.carry(&inp, sa, &xk);
                }
                if kern.settle(&inp, len, &mut floor) {
                    break;
                }
                kern.allocate(&inp, floor);
                if !relay {
                    kern.from_start(&inp);
                    kern.walk_nodes(&inp, 0.0, g.tau);
                }
            }
            kern.sums_on(&inp, sa, g.tau);
            let err = distance(kern.kick, truth);
            let booked = booked_on(&mut kern, &inp, g.tau, false);
            let mut x = Vec::new();
            let ln = kern.x_at(&inp, g.tau, &mut x);
            let (dx, dl) = (rel(&to_step(&kern, &x, g.tau), &x_end), (ln - law).abs());
            eprintln!("s_a {sa} {}: points {} (step {m_step}), kick error {err:.2e}, booked {:.2e}, state {dx:.2e}, law {dl:.2e}", if relay { "laid again" } else { "carried" }, kern.points, booked * kern.force * len);
            assert!(err <= booked * kern.force * len, "s_a {sa} relay {relay}: kick {err:e}");
            assert!(dx < tol && dl < tol, "s_a {sa} relay {relay}: state {dx:e}, law {dl:e}");
            out.push((kern.kick, booked * kern.force * len));
        }
        let d = distance(out[0].0, out[1].0);
        assert!(d <= out[0].1 + out[1].1, "s_a {sa}: the two ways differ by {d:e}");
        kern.run(&inp);
        let xk: Vec<C64> = x1.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * sa)).collect();
        kern.restart(&inp, sa, &xk);
        eprintln!("s_a {sa}: the two ways differ by {d:.2e}; restart took {} units ({} points)", kern.restart_units, kern.points);
    }
}

/// Fast-turning pairs on Filon weights over partial pieces: a level 250/τ above two slow ones, coupled to them by a
/// slot weakly enough that the bounds of its turns fit the room b (`walk`, step 4); the walk frees those turns and puts
/// the fast pairs on Filon weights. The whole step, the piece before a jump and, after `restart`
/// from a new state, the piece after it -- each by the partial moments on its own interval -- against RK4, within
/// what the step books for the piece times the kick's unit on it (`force_scale` times its length: a piece's kick may
/// cancel, the unit does not; ∫‖f‖ ds printed beside it). Measured 12-04 (b = 4.1e-4): every piece's error 2–7·10⁻⁵ absolute, ≤ 1.4e-3
/// of |kick| on the whole step -- the Filon walk's own level before any piece was cut (`KERNEL_one_path.md`).
#[test]
fn filon_pairs_hold_on_the_pieces_before_and_after_a_jump() {
    let n = 3;
    let blocks = vec![vec![0, 1, 2]];
    let g0 = vec![c(0.0, -0.1), c(0.02, 0.0), c(0.0, 0.0), c(0.02, 0.0), c(0.4, -0.15), c(0.02, 0.0), c(0.0, 0.0), c(0.02, 0.0), c(250.0, -0.2)];
    let g1 = vec![c(0.0, 0.0), c(0.2, 0.0), c(1e-4, 0.0), c(0.2, 0.0), c(0.0, 0.0), c(1e-4, 0.0), c(1e-4, 0.0), c(1e-4, 0.0), c(0.0, 0.0)];
    let d0 = vec![c(0.3, 0.0), c(0.1, 0.0), c(0.4, 0.0), c(0.1, 0.0), c(-0.2, 0.0), c(0.2, 0.0), c(0.4, 0.0), c(0.2, 0.0), c(0.1, 0.0)];
    let d1 = vec![c(0.0, 0.0), c(0.2, 0.0), c(0.3, 0.0), c(0.2, 0.0), c(0.0, 0.0), c(0.1, 0.0), c(0.3, 0.0), c(0.1, 0.0), c(0.0, 0.0)];
    let zero = vec![C64::ZERO; 9];
    let g = Gen { n, blocks, g0, gk: vec![(g1, 1.3, C64::cis(0.2))], grads: vec![[d0, zero.clone(), zero.clone()], [d1, zero.clone(), zero]], tau: 1.0 };
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let steps = 200_000;
    let mut kern = Kernel::default();
    for (x0, x_new) in [
        (vec![c(0.6, 0.1), c(0.4, -0.2), c(0.5, 0.3)], vec![c(0.1, 0.5), c(0.7, 0.0), c(0.3, -0.4)]),
        (vec![c(0.1, 0.5), c(0.7, 0.0), c(0.3, -0.4)], vec![c(0.6, 0.1), c(0.4, -0.2), c(0.5, 0.3)]),
    ] {
        let inp = g.input(&x0, tol);
        for sstar in [0.27, 0.61] {
            kern.run(&inp);
            assert!(take_kernel_failure().is_none());
            assert!(!kern.filon.is_empty(), "no Filon pair ({} points)", kern.points);
            let first = booked_on(&mut kern, &inp, g.tau, true);
            kern.sums_on(&inp, 0.0, g.tau);
            let (truth, _, _, size) = g.rk4(&x0, 0.0, g.tau, steps);
            let err = distance(kern.kick, truth);
            eprintln!("whole: {:.2e} of |kick| {:.2e}, ∫‖f‖ {:.2e}, booked {first:.2e} ({} points, {} Filon pairs)", err, distance(truth, [0.0; 3]), size, kern.points, kern.filon.len());
            assert!(err <= first * kern.force * g.tau, "whole: {err:e}");
            kern.sums_on(&inp, 0.0, sstar);
            let (truth, _, _, size) = g.rk4(&x0, 0.0, sstar, steps);
            let err = distance(kern.kick, truth);
            eprintln!("s* {sstar}: before {:.2e} of |kick| {:.2e}, ∫‖f‖ {:.2e}", err, distance(truth, [0.0; 3]), size);
            assert!(err <= first * kern.force * sstar, "before {sstar}: {err:e}");
            let xk: Vec<C64> = x_new.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * sstar)).collect();
            kern.restart(&inp, sstar, &xk);
            kern.sums_on(&inp, sstar, g.tau);
            let (truth, _, _, size) = g.rk4(&x_new, sstar, g.tau, steps);
            let err = distance(kern.kick, truth);
            let after = booked_on(&mut kern, &inp, g.tau, false);
            eprintln!("s* {sstar}: after {:.2e} of |kick| {:.2e}, ∫‖f‖ {:.2e}, booked {after:.2e}", err, distance(truth, [0.0; 3]), size);
            assert!(err <= after * kern.force * (g.tau - sstar), "after {sstar}: {err:e}");
        }
    }
}

/// The account after a jump (LIMIT_F §12.3, LIMIT_S §27.5): two blocks of three, the second's gradients 10⁻⁷ of the
/// first's. A jump puts the state almost wholly into the second block: the account is the new state's (`restart`,
/// `settle`: the entries off the walk, the rings and the drops on what the carry saw), and each piece's kick is RK4's
/// within booked + rule plus the walk's rests, times the kick's unit on it.
#[test]
fn the_account_is_the_new_states_after_a_jump() {
    let n = 6;
    let blocks = vec![vec![0, 1, 2], vec![3, 4, 5]];
    let mut rnd = Lcg(11);
    let g0 = blocked(n, &blocks, &mut rnd, 1.5, true, 0.2);
    let gk: Vec<(Vec<C64>, f64, C64)> = (0..2).map(|k| (blocked(n, &blocks, &mut rnd, 0.15, false, 0.0), 0.6 + 0.9 * k as f64, C64::cis(0.4 * k as f64))).collect();
    let grads: Vec<[Vec<C64>; 3]> = (0..3)
        .map(|_| {
            std::array::from_fn(|_| {
                let mut d = blocked(n, &blocks, &mut rnd, 0.3, false, 0.0);
                for &p in &blocks[1] {
                    for &q in &blocks[1] {
                        d[p * n + q] = d[p * n + q].scale(1e-7);
                    }
                }
                d
            })
        })
        .collect();
    let g = Gen { n, blocks, g0, gk, grads, tau: 1.0 };
    let x0: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let inp = g.input(&x0, tol);
    let mut kern = Kernel::default();
    kern.run(&inp);
    assert!(take_kernel_failure().is_none());
    eprintln!("pairs {} on the nodes {} booked {:.2e}", kern.pairs.len(), kern.kept.len(), kern.booked);
    assert!(kern.booked + kern.off_booked <= tol);
    let steps = 20_000;
    let s1 = 0.4;
    kern.sums_on(&inp, 0.0, s1);
    let (truth, _, _, _) = g.rk4(&x0, 0.0, s1, steps);
    let err = distance(kern.kick, truth);
    let first = booked_on(&mut kern, &inp, s1, true);
    eprintln!("before: kick error {:.2e} of {:.2e}, booked {first:.2e} of {:.2e}", err, distance(truth, [0.0; 3]), kern.force * s1);
    assert!(err <= first * kern.force * s1, "before: {err:e}");
    let x1: Vec<C64> = (0..n).map(|p| if p < 3 { rnd.c(1e-3) } else { rnd.c(1.0) }).collect();
    let xk: Vec<C64> = x1.iter().enumerate().map(|(p, v)| *v * C64::cis(kern.centre[p] * s1)).collect();
    kern.restart(&inp, s1, &xk);
    kern.sums_on(&inp, s1, g.tau);
    let (truth, _, _, _) = g.rk4(&x1, s1, g.tau, steps);
    let err = distance(kern.kick, truth);
    let after = booked_on(&mut kern, &inp, g.tau, false);
    eprintln!("after: kick error {:.2e} of {:.2e}, booked {after:.2e} of {:.2e}", err, distance(truth, [0.0; 3]), kern.force * (g.tau - s1));
    assert!(err <= after * kern.force * (g.tau - s1), "after: {err:e}");
}

/// A beat slot whose entries leave the walk by the one bound (`Kernel::account`, LIMIT_F §52.1.1): two slots on one
/// block of four, the second 10⁻⁷ of the first in its generator and its gradients. The entries off the walk (those
/// faster than the cheapest open cap) are the second slot's alone -- the first's do not fit the room --, and the kick
/// over the step is RK4's with both slots within booked + off_booked·e^{−ln N/2} + the rule's bound plus the walk's rest,
/// times the kick's unit.
#[test]
fn a_slot_within_the_room_leaves_the_walk_by_its_entries_bounds() {
    let n = 4;
    let blocks = vec![vec![0, 1, 2, 3]];
    let mut rnd = Lcg(5);
    let g0 = blocked(n, &blocks, &mut rnd, 1.5, true, 0.2);
    let big = blocked(n, &blocks, &mut rnd, 0.15, false, 0.0);
    let tiny: Vec<C64> = blocked(n, &blocks, &mut rnd, 0.15, false, 0.0).iter().map(|c| c.scale(1e-7)).collect();
    let grads: Vec<[Vec<C64>; 3]> = (0..3).map(|q| std::array::from_fn(|_| blocked(n, &blocks, &mut rnd, if q == 2 { 3e-8 } else { 0.3 }, false, 0.0))).collect();
    let all = Gen { n, blocks, g0, gk: vec![(big, 0.9, C64::cis(0.2)), (tiny, 2.3, C64::cis(0.5))], grads, tau: 1.0 };
    let x0: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let inp = all.input(&x0, tol);
    let mut kern = Kernel::default();
    kern.run(&inp);
    assert!(take_kernel_failure().is_none());
    let off: Vec<usize> = kern.terms.iter().filter(|t| t.omega.re.abs() > kern.cap).map(|t| t.ki).collect();
    eprintln!("cap {:.3}, entries off {} (slot 2: {}), walk booked {:.2e}", kern.cap, off.len(), off.iter().filter(|&&k| k == 1).count(), kern.off_booked);
    assert!(!off.is_empty() && off.iter().all(|&k| k == 1), "entries off by slot: {off:?}");
    assert!(kern.booked + kern.off_booked <= tol);
    kern.sums_on(&inp, 0.0, 1.0);
    let mut x = Vec::new();
    let law = kern.x_at(&inp, 1.0, &mut x);
    let (truth, _, _, _) = all.rk4(&x0, 0.0, 1.0, 20_000);
    let err = distance(kern.kick, truth);
    let claim = kern.booked + kern.off_booked * (-0.5 * law).exp() + kern.rule + kern.walk_err;
    eprintln!("kick error {:.2e} of {:.2e}, booked {claim:.2e} of {:.2e}", err, distance(truth, [0.0; 3]), kern.force);
    assert!(err <= claim * kern.force, "{err:e}");
}

/// A step whose slots couple but whose gradients are all zero (force scale 0, read kick c 0): the entries off the
/// walk are still booked at the state's own error, 2·max(c/force, 1) = 2 times their bound -- no NaN, no refusal, no
/// kick --, so the walk keeps the slot that does not fit the room and the state at τ is RK4's within the walk's
/// rest plus the entries' part (2‖δx‖/‖x‖, the account's reading of a state error). Without the floor 1 the factor
/// was 0: every entry left the walk unbooked.
#[test]
fn a_step_without_gradients_books_the_entries_off_the_walk_at_the_states_own_error() {
    let n = 4;
    let blocks = vec![vec![0, 1, 2, 3]];
    let mut rnd = Lcg(5);
    let g0 = blocked(n, &blocks, &mut rnd, 1.5, true, 0.2);
    let big = blocked(n, &blocks, &mut rnd, 0.15, false, 0.0);
    let tiny: Vec<C64> = blocked(n, &blocks, &mut rnd, 0.15, false, 0.0).iter().map(|c| c.scale(1e-7)).collect();
    let zero = vec![C64::ZERO; n * n];
    let grads: Vec<[Vec<C64>; 3]> = (0..3).map(|_| std::array::from_fn(|_| zero.clone())).collect();
    let all = Gen { n, blocks, g0, gk: vec![(big, 0.9, C64::cis(0.2)), (tiny, 2.3, C64::cis(0.5))], grads, tau: 1.0 };
    let x0: Vec<C64> = (0..n).map(|_| rnd.c(1.0)).collect();
    let tol = motion_core::units::KERNEL_TOLERANCE;
    let inp = all.input(&x0, tol);
    let mut kern = Kernel::default();
    kern.run(&inp);
    assert!(take_kernel_failure().is_none());
    assert_eq!(kern.force, 0.0);
    let off: Vec<usize> = kern.terms.iter().filter(|t| t.omega.re.abs() > kern.cap).map(|t| t.ki).collect();
    kern.sums_on(&inp, 0.0, 1.0);
    let mut x = Vec::new();
    let law = kern.x_at(&inp, 1.0, &mut x);
    let (_, x_end, _, _) = all.rk4(&x0, 0.0, 1.0, 20_000);
    let err = rel(&to_step(&kern, &x, 1.0), &x_end);
    let claim = kern.off_booked * (-0.5 * law).exp() + kern.walk_err;
    eprintln!("cap {:.3}, entries off {} (slot 2: {}), off_booked {:.2e}, walk's rest {:.2e}; state error {err:.2e}", kern.cap, off.len(), off.iter().filter(|&&k| k == 1).count(), kern.off_booked, kern.walk_err);
    assert!(2.0 * err <= claim, "state error {err:e}, booked {claim:e}");
    assert!(!off.is_empty() && off.iter().all(|&k| k == 1), "entries off by slot: {off:?}");
    assert!(kern.off_booked > 0.0 && kern.off_booked.is_finite() && kern.booked.is_finite() && kern.walk_err.is_finite());
    assert!(kern.kick == [0.0; 3]);
}

#[test]
fn filon_moments_match_a_fine_rule_on_any_piece_and_turn() {
    // q_l = ∫_{c−h}^{c+h} P_l e^{iκt} against a Gauss rule far past the integrand's degree and turn
    let (mut a, mut bes, mut bc, mut q, mut pl) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &(c0, h) in &[(0.0, 1.0), (-0.6, 0.3), (0.45, 0.55), (0.9, 1e-3), (-0.2, 1e-9)] {
        for &kappa in &[1e-6, 0.7, -3.0, 40.0, -900.0, 2500.0] {
            for &m in &[1usize, 2, 7, 60, 150] {
                shifted_legendre(c0, h, m, &mut a);
                filon_moments(kappa, c0, h, m, &a, &mut bes, &mut bc, &mut q);
                let k = (m + (kappa as f64).abs() as usize * 2 + 80) / 2 + 40;
                let rule = crate::quadrature::rule(k);
                let mut worst: f64 = 0.0;
                for (l, ql) in q.iter().enumerate() {
                    let mut r = C64::ZERO;
                    for (x, w) in rule.nodes.iter().zip(&rule.weights) {
                        let t = c0 + h * x;
                        legendre(t, l + 1, &mut pl);
                        r += C64::cis(kappa * t).scale(h * w * pl[l]);
                    }
                    worst = worst.max((*ql - r).norm_sqr().sqrt());
                }
                assert!(worst < 1e-11 * h.max(1e-300).min(1.0).max(1e-12) + 1e-13, "c {c0} h {h} κ {kappa} m {m}: {worst:e}");
            }
        }
    }
}

#[test]
fn a_pairs_sum_in_the_pieces_basis_matches_the_moments() {
    // Σ_l c_l q_l (moments per frequency) = h e^{iκc} Σ_j d_j ∫P_j e^{iκhx} (coefficients per pair, `to_piece`),
    // c the coefficients of an envelope sampled on the step's rule (`envelope_coefficients`)
    let (mut a, mut bes, mut bc, mut q, mut rows, mut coef) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &m in &[3usize, 20, 75] {
        let rule = crate::quadrature::rule(m);
        let env: Vec<C64> = rule.nodes.iter().map(|&t| C64::cis(3.0 * t).scale(1.0 + 0.3 * t * t)).collect();
        let fac: Vec<f64> = rule.nodes.iter().map(|&t| 1.0 + 0.01 * t).collect();
        envelope_coefficients(&rule.nodes, &rule.weights, &fac, &env, &[true], &mut rows, &mut coef);
        for &(c0, h) in &[(0.0, 1.0), (-0.6, 0.3), (0.45, 0.55)] {
            shifted_legendre(c0, h, m, &mut a);
            let mut d = vec![C64::ZERO; m];
            to_piece(&a, &coef, &mut d);
            for &kappa in &[0.0, 0.7, -3.0, 40.0] {
                filon_moments(kappa, c0, h, m, &a, &mut bes, &mut bc, &mut q);
                let by_moments = q.iter().zip(&coef).fold(C64::ZERO, |s, (x, y)| s.mul_add(*x, *y));
                bessel_factors(kappa, h, m, &mut bes, &mut bc);
                let by_pair = bc.iter().zip(&d).fold(C64::ZERO, |s, (x, y)| s.mul_add(*x, *y)) * C64::cis(kappa * c0).scale(h);
                // and the interpolant's own integral against a fine rule
                let fine = crate::quadrature::rule(200);
                let mut truth = C64::ZERO;
                for (x, w) in fine.nodes.iter().zip(&fine.weights) {
                    let t = c0 + h * x;
                    let mut lp = Vec::new();
                    legendre(t, m, &mut lp);
                    let g = coef.iter().zip(&lp).fold(C64::ZERO, |s, (cl, p)| s + cl.scale(*p));
                    truth += (g * C64::cis(kappa * t)).scale(h * w);
                }
                let scale = 1.0 + truth.norm_sqr().sqrt();
                assert!((by_moments - truth).norm_sqr().sqrt() < 1e-11 * scale, "m {m} c {c0} κ {kappa}");
                assert!((by_pair - truth).norm_sqr().sqrt() < 1e-11 * scale, "m {m} c {c0} κ {kappa}");
            }
        }
    }
}

#[test]
fn the_tail_degree_is_the_first_degree_within_tol() {
    // the doubling search against the degree-by-degree scan
    for &tol in &[1e-3, 4.1e-4, 1e-8, 1e-14] {
        for i in 0..400 {
            let kappa = 1e-3 * 1.05f64.powi(i);
            let mut l = (kappa - 0.5).ceil().max(0.0) as usize;
            while crate::quadrature::tail(kappa, l) > tol {
                l += 1;
            }
            assert_eq!(tail_degree(kappa, tol), l, "κ {kappa} tol {tol}");
        }
    }
}

#[test]
fn the_upward_bessel_values_match_millers() {
    // past x > m + 1 the upward recurrence, against Miller's from far past x (asked for more degrees than x)
    let (mut up, mut miller) = (Vec::new(), Vec::new());
    for &x in &[3.5, 12.0, 40.0, 151.0, 2500.0, 1.0e5] {
        for &m in &[1usize, 2, 3, 10, 75, 150] {
            if !(x > m as f64 + 1.0) {
                continue;
            }
            spherical_bessel(x, m, &mut up);
            spherical_bessel(x, x as usize + 2, &mut miller);
            for n in 0..m {
                assert!((up[n] - miller[n]).abs() < 1e-12 * (1.0 / x).max(1e-300) + 1e-15, "x {x} m {m} n {n}: {} {}", up[n], miller[n]);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[test]
fn short_gap_matches_general_advance_and_both_bookings() {
    let mut rnd = Lcg(46127);
    for n in [3, 5] {
        let block: Vec<usize> = (0..n).rev().collect();
        let mut single = Lay::default();
        single.set(std::slice::from_ref(&block), n);
        // A trailing empty block forces the general loop without changing
        // the row order, the contributing blocks or the matrix strides.
        let mut general = Lay::default();
        general.set(&[block, vec![]], n);
        for sign in [-1.0, 1.0] {
            let mut random = |len: usize| (0..len).map(|_| rnd.next()).collect::<Vec<_>>();
            let (mut x, mut y) = (random(n + LANES), random(n + LANES));
            x[n..].fill(f64::NAN);
            y[n..].fill(f64::NAN);
            let (mut xr, mut yi) = (x.clone(), y.clone());
            let mut a = AdvScratch::default();
            a.fit(n);
            a.acc_r = random(n + LANES);
            a.acc_i = random(n + LANES);
            let mut b = a.clone();
            for j in 0..20 {
                // Inactive lanes may read padding but must never feed an active lane.
                let [mr, mi, ar, ai, br, bi]: [Vec<f64>; 6] = std::array::from_fn(|_| {
                    let mut m = random(single.npp + LANES);
                    m[n * n..].fill(f64::NAN);
                    m
                });
                let step = |lay: &Lay, r: &mut [f64], i: &mut [f64], sc: &mut AdvScratch| {
                    advance(lay, r, i, (&mr, &mi), sign, Some((&ar, &ai, &br, &bi, 0.012 * j as f64)), true, sc)
                };
                step(&single, &mut x, &mut y, &mut a);
                step(&general, &mut xr, &mut yi, &mut b);
                for (v, w) in [(&x, &xr), (&y, &yi), (&a.acc_r, &b.acc_r), (&a.acc_i, &b.acc_i), (&a.w2r, &b.w2r), (&a.w2i, &b.w2i)] {
                    for q in 0..n {
                        assert!(v[q].is_finite());
                        assert_eq!(v[q].to_bits(), w[q].to_bits(), "n={n}, sign={sign}, gap={j}, row={q}");
                    }
                }
            }
        }
    }
}

/// Kick frequencies include pair rates and all coupling turns on reversed
/// pairs when every coupling has a slot. Compare all four lists, including
/// their tie order, with independently sorting the original keys.
#[test]
fn frequency_orders_agree_with_four_stable_sorts() {
    let n = 8;
    let mut case = Gen {
        n,
        blocks: vec![vec![6, 0, 2], vec![5, 4, 7, 3, 1]],
        g0: vec![C64::ZERO; n * n],
        gk: [1.75, -1.75, 1.75, -0.0].into_iter()
            .map(|nu| (vec![C64::ONE; n * n], nu, C64::ONE)).collect(),
        grads: (0..5).map(|_| std::array::from_fn(|_| vec![C64::ONE; n * n])).collect(),
        tau: 1.0,
    };
    let x0 = vec![C64::ONE; n];
    let mut k = Kernel::default();
    for i in 0..n {
        case.g0[i * n + i] = c(i as f64 * 1.75, -0.25);
    }
    let ordered = |keys: &[f64]| {
        let mut idx: Vec<_> = (0..keys.len()).collect();
        idx.sort_by(|&a, &b| keys[b].abs().total_cmp(&keys[a].abs()));
        idx
    };
    for pass in 0..4 {
        match pass {
            1 => case.gk[0].0[6 * n + 2] = C64::ZERO, // one coupling missing
            2 => { case.gk[0].0.fill(C64::ONE); case.grads.pop(); case.gk[3].1 = 11.17; }, // slot without a gradient
            3 => { case.gk.clear(); case.grads.truncate(1); },
            _ => {}
        }
        let inp = case.input(&x0, motion_core::units::KERNEL_TOLERANCE);
        k.decompose(&inp);
        k.terms(&inp);
        assert!(take_kernel_failure().is_none());
        let full = k.terms.len() == k.pairs.len() * inp.gk.len() && inp.gk.len() + 1 == inp.grads.len();
        assert_eq!(full, pass == 0 || pass == 3);
        let fastest: Vec<_> = k.kfreq.chunks_exact(inp.grads.len())
            .map(|fr| fr.iter().fold(0.0f64, |a, f| a.max(f.abs()))).collect();
        assert_eq!(k.pkey, fastest);
        assert_eq!(k.pkord, ordered(&fastest));
        assert_eq!(k.pord, ordered(&k.rate));
        assert_eq!(k.kord, ordered(&k.kfreq));
        assert_eq!(k.tord, ordered(&k.terms.iter().map(|x| x.omega.re).collect::<Vec<_>>()));
        let mut union: Vec<_> = k.kfreq.iter().chain(&k.rate).map(|v| v.abs())
            .chain(k.terms.iter().map(|term| term.omega.re.abs())).collect();
        union.push(0.0);
        union.sort_by(|a, b| b.total_cmp(a));
        union.dedup();
        k.predict(&inp);
        k.on_piece = k.terms.is_empty();
        for floor in [f64::NEG_INFINITY, 1.75, f64::INFINITY] {
            k.allocate(&inp, floor);
            let mut want: Vec<_> = union.iter().copied().filter(|&key| key > floor).collect();
            if want.is_empty() {
                want.push(union[0]);
            }
            assert_eq!(k.cands, want);
        }
    }
}


/// Reordering blocks, leaving a state out, and reusing the same kernel on
/// zero and sparse slots must not change the sums used by the kick account.
#[test]
fn couplings_and_kick_forms_match_scalar_sums_bit_for_bit() {
    let n = 11;
    let blocks = vec![vec![9, 2, 6], vec![4, 8, 1, 10, 7], vec![3, 0]];
    let mut rnd = Lcg(1729);
    let mut g = Gen {
        n,
        g0: blocked(n, &blocks, &mut rnd, 1.5, true, 0.2),
        gk: (0..3).map(|k| (blocked(n, &blocks, &mut rnd, 0.12, false, 0.0), 0.4 + 0.7 * k as f64, C64::cis(0.37 * k as f64))).collect(),
        grads: (0..4).map(|_| std::array::from_fn(|_| blocked(n, &blocks, &mut rnd, 0.3, false, 0.0))).collect(),
        blocks,
        tau: 1.0,
    };
    let x0 = vec![C64::ONE; n];
    let mut kernel = Kernel::default();
    for sparse in [false, true] {
        if sparse {
            g.grads[1][2].fill(C64::ZERO);
            for v in &mut g.grads[2] {
                for x in v.iter_mut().step_by(2) {
                    *x = C64::ZERO;
                }
            }
            g.gk[0].0.fill(C64::ZERO);
            for x in g.gk[1].0.iter_mut().skip(2).step_by(3) {
                *x = C64::ZERO;
            }
            for x in &mut g.gk[2].0[4*n..5*n] {
                *x = C64::ZERO;
            }
            g.blocks.rotate_right(1);
        }
        let input = g.input(&x0, motion_core::units::KERNEL_TOLERANCE);
        kernel.decompose(&input);
        kernel.terms(&input);
        assert!(take_kernel_failure().is_none());
        let slots = input.grads.len();
        let np = kernel.pairs.len();
        let v = &kernel.v;
        let bits = |z: C64| (z.re.to_bits(), z.im.to_bits());
        let mut terms = kernel.terms.iter();
        for (ki, &(gk, nu, ph)) in input.gk.iter().enumerate() {
            for (e, &(a,b)) in kernel.pairs.iter().enumerate() {
                let block = &g.blocks[kernel.block_of[a]];
                let mut s = C64::ZERO;
                for &p in block {
                    let mut x = C64::ZERO;
                    let mut any = false;
                    for &q in block {
                        let g = gk[p * n + q];
                        if g != C64::ZERO {
                            x = x.mul_add(g, v[q * n + b]);
                            any = true;
                        }
                    }
                    if any {
                        s = s.mul_add(kernel.w[a * n + p], x);
                    }
                }
                if s != C64::ZERO {
                    let term = terms.next().expect("missing coupling");
                    let g = C64::new(0.0, -1.0) * s * ph;
                    assert_eq!((term.e, term.a, term.b, term.ki), (e, a, b, ki));
                    assert_eq!(bits(term.g), bits(g));
                    assert_eq!(bits(term.omega), bits(kernel.lam[a] - kernel.lam[b] - C64::real(nu)));
                }
            }
        }
        assert!(terms.next().is_none());
        for (j, &a) in kernel.lay.perm.iter().enumerate() {
            let block = &g.blocks[kernel.block_of[a]];
            for ax in 0..3 {
                let mut sum = 0.0f64;
                for gr in &input.grads {
                    let grad = gr[ax];
                    let mut gv = 0.0f64;
                    let mut gdv = 0.0f64;
                    for &p in block {
                        let mul = |adj| block.iter().fold(C64::ZERO, |u, &q| {
                            let x = if adj { grad[q * n + p].conj() } else { grad[p * n + q] };
                            u.mul_add(x, v[q * n + a])
                        });
                        gv += mul(false).norm_sqr();
                        gdv += mul(true).norm_sqr();
                    }
                    sum += 0.5 * (gv.sqrt() + gdv.sqrt());
                }
                assert_eq!(kernel.colsum[j * 3 + ax].to_bits(), sum.to_bits());
            }
        }
        for (e, &(a, b)) in kernel.pairs.iter().enumerate() {
            let block = &g.blocks[kernel.block_of[a]];
            for (si, gr) in input.grads.iter().enumerate() {
                let mut kf = 0.0;
                for (ax, grad) in gr.iter().enumerate() {
                    let mut f = C64::ZERO;
                    for &p in block {
                        let t = block.iter().fold(C64::ZERO, |u, &q| u.mul_add(grad[p * n + q], v[q * n + a]));
                        f = f.mul_add(v[p * n + b].conj(), t);
                    }
                    assert_eq!(bits(kernel.fk[(si * 3 + ax) * np + e]), bits(f));
                    kf += f.norm_sqr();
                }
                assert_eq!(kernel.kf[e * slots + si].to_bits(), kf.sqrt().to_bits());
            }
        }
    }
}

#[test]
fn kick_ranks_match_full_order_for_ties_and_zero() {
    let sig = [1.0, 0.0, f64::INFINITY, -0.0, 1.0, 0.0, 0.0, f64::NAN, 1.0];
    let mut order: Vec<_> = (0..sig.len()).collect();
    order.sort_by(|&a, &b| sig[a].total_cmp(&sig[b]));
    for (r, &i) in order.iter().enumerate() { assert_eq!(kick_rank(&sig, i), r + 1); }
}

#[test]
fn packed_ranks_keep_every_bit_and_the_input_order_on_ties() {
    // Include distinct values with the same leading bits, reverse their
    // low bits, and interleave ties, signed zeroes and non-finite keys.
    let mut order = Vec::new();
    for len in [0usize, 1, 3, 4, 5, 17, 256, 257, 1025] {
        let values: Vec<_> = (0..len).map(|i| match i % 13 {
            0 => -0.0,
            1 => 0.0,
            2 => f64::INFINITY,
            3 => f64::from_bits(f64::NAN.to_bits() + (i % 4) as u64),
            4 => -f64::INFINITY,
            5 => 1.0,
            _ => f64::from_bits(1.0_f64.to_bits() + ((len - i) % 127) as u64),
        }).collect();
        for descending in [false, true] {
            let mut want: Vec<_> = (0..len).collect();
            want.sort_by(|&a, &b| {
                let cmp = values[a].total_cmp(&values[b]);
                if descending { cmp.reverse() } else { cmp }
            });
            let flip = if descending { u64::MAX } else { 0 };
            ordered(len, |i| total_key(values[i]) ^ flip, &mut order);
            assert_eq!(order, want);
        }
    }
}

#[test]
fn the_force_scale_keeps_tail_entries_and_propagates_nan() {
    let v = [C64::ONE, c(0.0, -3.0), c(1.0, -2.0), c(3.0, 4.0), c(-5.0, 12.0), c(15.0, 8.0)];
    for n in 0..=v.len() {
        let expected = v[..n].iter().map(|z| z.norm_sqr()).fold(0.0, larger).sqrt();
        assert_eq!(force_scale(&[[&[], &v[..n], &[]]]), expected);
    }
    for i in 0..v.len() {
        let mut x = v;
        x[i].re = f64::NAN;
        assert!(force_scale(&[[&x, &v, &v]]).is_nan());
    }
}

#[test]
fn a_gauss_midpoint_also_supplies_the_state_for_diffusion() {
    let k = case();
    let inp = input(&k, &k.x0, k.tau, k.p, motion_core::units::KERNEL_TOLERANCE);
    let mut kern = Kernel::default();
    kern.run(&inp);
    assert!(!kern.on_piece);
    let mid = k.tau * 0.5;
    for n in [5, 6, 11, 12] {
        kern.points = n;
        kern.from_start(&inp);
        kern.take_spent();
        kern.walk_nodes(&inp, 0.0, k.tau);
        let per_node = (kern.walked.len() + 2) * kern.lay.npp + kern.lay.ns;
        assert_eq!(kern.take_spent(), COMPLEX * (per_node * (kern.node_s.len() - 1)) as f64);
        assert_eq!(kern.node_s.iter().filter(|&&s| s == mid).count(), 1);
        assert!(kern.node_s.windows(2).all(|s| s[0] < s[1]));
        let rule = crate::quadrature::rule(n);
        assert_eq!(kern.gnode.len(), n);
        for (j, &i) in kern.gnode.iter().enumerate() {
            assert_eq!(kern.gauss_of[i], j);
            assert_eq!(kern.node_s[i], mid * (rule.nodes[j] + 1.0));
            assert_eq!(kern.weights[i - 1], mid * rule.weights[j]);
        }
        let mut state = Vec::new();
        let law = kern.x_at(&inp, mid, &mut state);
        let norm: f64 = state.iter().map(|v| v.norm_sqr()).sum();
        assert!((law - (norm / kern.norm0).ln()).abs() < 1e-13);
    }
}

#[test]
fn matching_gradients_share_only_the_exact_adjoint_products() {
    let n = 8;
    let blocks = vec![vec![7, 0, 5], vec![3, 6, 1, 4, 2]];
    let mut rnd = Lcg(751);
    let mut g = Gen {
        n,
        g0: blocked(n, &blocks, &mut rnd, 1.5, true, 0.2),
        gk: [2.0, 1.0, -2.0].into_iter()
            .map(|nu| (blocked(n, &blocks, &mut rnd, 0.12, false, 0.0), nu, C64::cis(nu))).collect(),
        grads: (0..4).map(|_| std::array::from_fn(|_| blocked(n, &blocks, &mut rnd, 0.3, false, 0.0))).collect(),
        blocks, tau: 1.0,
    };
    for axis in 0..3 {
        for i in 0..n {
            for j in 0..n {
                g.grads[3][axis][j*n+i] = g.grads[1][axis][i*n+j].conj();
            }
        }
    }
    let x0 = vec![C64::ONE; n];
    let input = g.input(&x0, motion_core::units::KERNEL_TOLERANCE);
    let mut kern = Kernel::default();
    kern.decompose(&input);
    kern.terms(&input);
    assert_eq!(kern.adjoint, [0, 3, 2, 1]);
    let bits = |k: &Kernel| k.fk.iter().flat_map(|v| [v.re.to_bits(), v.im.to_bits()])
        .chain(k.kf.iter().chain(&k.colk).map(|x| x.to_bits())).collect::<Vec<_>>();
    let shared = bits(&kern);
    // Frequency itself does not enter the forms. Disable pairing and
    // recompute both directions independently on the same decomposition.
    g.gk[2].1 = -3.0;
    kern.terms(&g.input(&x0, motion_core::units::KERNEL_TOLERANCE));
    assert_eq!(kern.adjoint, [0, 1, 2, 3]);
    assert_eq!(bits(&kern), shared);
    g.gk[2].1 = -2.0;
    g.grads[3][2][3*n+6].im = g.grads[3][2][3*n+6].im.next_up();
    kern.terms(&g.input(&x0, motion_core::units::KERNEL_TOLERANCE));
    assert_eq!(kern.adjoint, [0, 1, 2, 3]);
}
