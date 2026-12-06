use super::*;

fn close(a: f64, b: f64, relative: f64) -> bool {
    (a - b).abs() <= relative * b.abs().max(1e-300)
}

/// The degree at a whole period over the window (ν = π) is 13, as the old engine's constant; a smaller phase needs
/// fewer degrees, never fewer than one.
#[test]
fn shape_degree_follows_the_rounding() {
    assert_eq!(shape_degree(std::f64::consts::PI), 13);
    assert_eq!(shape_degree(0.0), 1);
    let mut last = 0;
    for k in 0..40 {
        let p = shape_degree(0.1 * k as f64);
        assert!(p >= last && p >= 1);
        last = p;
    }
}

/// The jackknife of a mean over g groups of one value each is the classical s/√g; the U statistic is the mean of
/// the products of distinct pairs.
#[test]
fn jackknife_and_u_statistic_are_their_formulas() {
    let x = [1.0, 4.0, 2.0, 7.0, 3.0];
    let g = x.len() as f64;
    let sum: f64 = x.iter().sum();
    let leave: Vec<f64> = x.iter().map(|v| (sum - v) / (g - 1.0)).collect();
    let mean = sum / g;
    let s2 = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (g - 1.0);
    assert!(close(jackknife(&leave), (s2 / g).sqrt(), 1e-14));
    let pairs: f64 = (0..3).flat_map(|i| (0..3).filter(move |&j| j != i).map(move |j| [1.0, 2.0, 3.0][i] * [1.0, 2.0, 3.0][j])).sum::<f64>() / 6.0;
    assert!(close(u_statistic(6.0, 14.0, 3), pairs, 1e-15));
}

/// Student t's quantiles against their tabulated values (scipy.stats.t.ppf), the symmetry below ½.
#[test]
fn student_t_quantiles_are_exact() {
    assert!(close(student_t_quantile(1.0, 0.025), 12.706_204_736_174_694, 1e-13));
    assert!(close(student_t_quantile(7.0, 0.025), 2.364_624_251_592_784, 1e-13));
    assert!(close(student_t_quantile(30.0, 0.025), 2.042_272_456_301_237_8, 1e-13));
    assert!(close(student_t_quantile(3.0, 0.4), 0.276_670_662_332_689_83, 1e-12));
    assert_eq!(student_t_quantile(3.0, 0.6), -student_t_quantile(3.0, 0.4));
}

/// Šidák's tail at one look is the family's, at m looks 1 − (1 − p)^{1/m}; Wilson's far end at no hit is z²/(N + z²)
/// and at every hit 1.
#[test]
fn sidak_and_unseen_are_their_formulas() {
    assert!(close(sidak(0.05, 1), 0.05, 1e-15));
    assert!(close(sidak(0.05, 10), 1.0 - 0.95_f64.powf(0.1), 1e-13));
    assert!(close(sidak(1e-20, 4), 0.25e-20, 1e-12));
    assert!(close(unseen(0, 100, 2.0), 4.0 / 104.0, 1e-15));
    assert!(close(unseen(100, 100, 2.0), 1.0, 1e-15));
    assert!(unseen(10, 100, 2.0) > 0.1);
}

/// The interval at 8 groups, one look, the tail 0.05: t_{7, 0.025}·SE; none without an SE or with one group.
#[test]
fn an_estimate_has_its_interval() {
    let e = Estimate { value: 1.0, se: Some(0.5), groups: 8 };
    assert!(close(e.interval(0.05, 1).unwrap(), 0.5 * 2.364_624_251_592_784, 1e-13));
    assert!(e.interval(0.05, 3).unwrap() > e.interval(0.05, 1).unwrap());
    assert_eq!(Estimate { se: None, ..e }.interval(0.05, 1), None);
    assert_eq!(Estimate { groups: 1, ..e }.interval(0.05, 1), None);
}

/// The share-move bound: none at w = 0; w·(a + max(m, min(a, m + 2aw)))²/(k_B/ħ) otherwise, a share beyond 1 as 1.
#[test]
fn the_share_move_bound_is_its_formula() {
    assert_eq!(Estimate::moved(0.0, 3.0, 1.0), 0.0);
    let (w, k, m) = (0.1_f64, 2.0_f64, 0.5_f64);
    let a = (2.0 * k).sqrt();
    let far = f64::max(m, f64::min(a, m + 2.0 * a * w));
    assert!(close(Estimate::moved(w, k, m), w * (a + far) * (a + far) / KT_PER_UK, 1e-15));
    assert_eq!(Estimate::moved(3.0, k, m), Estimate::moved(1.0, k, m));
}

/// A held atom whose κ is α + β(t − 1) on the window [0, 2] (origin 0, degree 3) on every axis.
fn linear(group: usize, alpha: f64, beta: f64) -> Observation {
    let moment = |j: i32| alpha * 2_f64.powi(j + 1) / (j + 1) as f64 + beta * (2_f64.powi(j + 2) / (j + 2) as f64 - 2_f64.powi(j + 1) / (j + 1) as f64);
    let window = AxisWindow {
        lower: 0.0,
        origin: 0.0,
        scale: 1.0,
        one: 2.0,
        kappa: 2.0 * alpha,
        kappa2: 2.0 * alpha * alpha + 2.0 * beta * beta / 3.0,
        moments: (0..4).map(moment).collect(),
    };
    Observation { group, status: Status::Held, rows: vec![0.25; 4], r: [0.0; 3], kappa: [alpha; 3], windows: std::array::from_fn(|_| Some(window.clone())) }
}

/// The estimators on hand-made atoms: the loss and the rows over the counted trajectories, the uncounted share; T the
/// held atoms' variance about the cloud's own path (a common drift β taken out by the Legendre series), so the
/// sample variance of α; every SE the jackknife of its own leave-one-group-out values.
#[test]
fn the_estimators_read_hand_made_atoms() {
    let (hm, beta) = (0.5, 0.3);
    let alphas = [[1.0, 2.0], [0.5, 1.5], [3.0, 2.5]];
    let mut observations = vec![];
    for (g, a) in alphas.iter().enumerate() {
        for &alpha in a {
            observations.push(linear(g, alpha, beta));
        }
        observations.push(Observation { status: Status::Lost, ..linear(g, 0.0, 0.0) });
    }
    observations.push(Observation { status: Status::Uncounted, ..linear(0, 0.0, 0.0) });
    let context = Context { hbar_over_mass: hm, trap_frequencies: [1.0, 2.0, 0.0] };
    let (out, work) = estimate(5.0, &observations, 3, &context);
    assert!(work.0 > 0.0);
    // The loss: 3 lost of 9 counted; its leave-one-group-out values are all 1/3.
    assert!(close(out.loss.value, 1.0 / 3.0, 1e-15) && out.loss.se.unwrap() < 1e-15 && out.loss.groups == 3);
    assert!(close(out.uncounted, 0.1, 1e-15));
    // The rows: P = E[A·ρ] over the counted trajectories, a lost one a zero (6 held of 9 at 0.25).
    assert!(close(out.rows[2].value, 0.25 * 6.0 / 9.0, 1e-15));
    let flat: Vec<f64> = alphas.iter().flatten().copied().collect();
    let n = flat.len() as f64;
    let mean = flat.iter().sum::<f64>() / n;
    let variance = flat.iter().map(|a| (a - mean) * (a - mean)).sum::<f64>() / (n - 1.0);
    for a in 0..3 {
        let t = out.temperature[a].unwrap();
        assert!(close(t.value, variance * hm / KT_PER_UK, 1e-12), "{} {}", t.value, variance * hm / KT_PER_UK);
    }
    // T's SE: the jackknife of the sample variance with each group's atoms left out.
    let leave: Vec<f64> = (0..3)
        .map(|g| {
            let rest: Vec<f64> = alphas.iter().enumerate().filter(|(i, _)| *i != g).flat_map(|(_, a)| a.iter().copied()).collect();
            let m = rest.iter().sum::<f64>() / rest.len() as f64;
            rest.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / (rest.len() as f64 - 1.0) * hm / KT_PER_UK
        })
        .collect();
    assert!(close(out.temperature[0].unwrap().se.unwrap(), jackknife(&leave), 1e-10));
    assert!(close(out.temperature_total.unwrap().value, out.temperature[1].unwrap().value, 1e-14));
    // n̄ from the window's mean square, none at a zero frequency.
    let square = flat.iter().map(|a| a * a + beta * beta / 3.0).sum::<f64>() / n;
    assert!(close(out.occupation[1].unwrap(), hm * square / 2.0 - 0.5, 1e-13));
    assert_eq!(out.occupation[2], None);
}

/// T ≥ 0 by the U statistic whatever the atoms; with one held atom no T; at t = 0 (no window) T from the
/// instantaneous κ.
#[test]
fn temperature_is_never_negative_and_needs_two_atoms() {
    let mut observations = vec![];
    for g in 0..4 {
        for k in 0..3 {
            let x = ((g * 7 + k * 3) % 5) as f64 * 0.37 - 0.6;
            observations.push(linear(g, x, 0.2 * x));
        }
    }
    let context = Context { hbar_over_mass: 1.0, trap_frequencies: [1.0; 3] };
    let (out, _) = estimate(1.0, &observations, 4, &context);
    assert!(out.temperature.iter().all(|t| t.unwrap().value >= 0.0));
    let (one, _) = estimate(1.0, &observations[..1], 1, &context);
    assert!(one.temperature[0].is_none() && one.temperature_total.is_none());
    let instant: Vec<Observation> = observations.iter().map(|o| Observation { windows: [None, None, None], ..o.clone() }).collect();
    let (zero, _) = estimate(0.0, &instant, 4, &context);
    let k: Vec<f64> = instant.iter().map(|o| o.kappa[0]).collect();
    let m = k.iter().sum::<f64>() / k.len() as f64;
    let v = k.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (k.len() as f64 - 1.0);
    assert!(close(zero.temperature[0].unwrap().value, v / KT_PER_UK, 1e-12));
}

/// No atom held, every trajectory counted (all lost): the loss is 1 and the rows P = E[A·ρ] are 0, numbers with their
/// SE, their count the sums'; T, n̄ and the path -- the held atoms' -- have no estimate. One
/// atom held: the rows read (P over every counted trajectory), still no T (one atom's ρ is no mean); two: T reads.
#[test]
fn a_level_with_fewer_than_two_atoms_held_reads_its_rows_not_its_temperature() {
    let lost: Vec<Observation> = (0..3).flat_map(|g| (0..2).map(move |_| Observation { group: g, status: Status::Lost, rows: vec![], r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] })).collect();
    let mut sums = GroupSums::new(4);
    for o in &lost {
        sums.add(o);
    }
    let context = Context { hbar_over_mass: 1.0, trap_frequencies: [1.0; 3] };
    let (all, leaves, _) = sums.estimate_leaves(5.0, 3, &context);
    assert!(all.rows.len() == 4 && all.rows.iter().all(|r| r.value == 0.0 && r.se == Some(0.0) && r.groups == 3), "{:?}", all.rows);
    assert!(all.loss.value == 1.0 && all.loss.se == Some(0.0));
    assert!(leaves.iter().all(|l| l.rows.iter().all(|r| r.value == 0.0) && l.loss.value == 1.0));
    assert!(all.temperature.iter().all(Option::is_none) && all.temperature_total.is_none());
    assert!(all.occupation.iter().chain(&all.path).all(Option::is_none));
    let with = |held: usize| {
        let mut s = GroupSums::new(4);
        for (i, o) in lost.iter().enumerate() {
            s.add(&if i < held { linear(i / 2, 1.0, 0.0) } else { o.clone() });
        }
        s.estimate(5.0, 3, &context).0
    };
    let one = with(1);
    assert!(one.rows.iter().all(|r| close(r.value, 0.25 / 6.0, 1e-15)) && one.temperature[0].is_none(), "one atom held: rows, no T");
    assert!(one.loss.value > 0.8 && one.occupation[0].is_some());
    let two = with(2);
    assert!(two.rows.iter().all(|r| close(r.value, 0.25 * 2.0 / 6.0, 1e-15)) && two.temperature[0].is_some(), "{:?}", two.rows);
}

/// Two runs on the same observations are bit-for-bit the same.
#[test]
fn the_estimate_is_reproducible() {
    let observations: Vec<Observation> = (0..16).map(|i| linear(i % 4, (i as f64).sin(), 0.1)).collect();
    let context = Context { hbar_over_mass: 1.0, trap_frequencies: [1.0; 3] };
    assert_eq!(estimate(1.0, &observations, 4, &context), estimate(1.0, &observations, 4, &context));
}

/// The normal's tail at z = 2 and its quantile.
#[test]
fn tails_through_the_incomplete_gamma() {
    assert!(close(normal_tail(2.0).0, 0.045_500_263_896_358_4, 1e-13));
    assert!(close(student_t_quantile(f64::INFINITY, 0.025), 1.959_963_984_540_054_5, 1e-13));
}

/// The rows and the loss alone, all and each group left out, are bit for bit `estimate_leaves`'s values of them.
#[test]
fn the_rows_and_loss_leaves_are_the_leaves_values() {
    let mut sums = GroupSums::new(4);
    // four groups, a lost one among them, and a fifth read with no observation
    for i in 0..12 {
        sums.add(&if i % 5 == 4 { Observation { status: Status::Lost, ..linear(i % 4, 0.0, 0.0) } } else { linear(i % 4, (i as f64).sin(), 0.2) });
    }
    let context = Context { hbar_over_mass: 0.5, trap_frequencies: [1.0, 2.0, 0.5] };
    let (all, leaves, _) = sums.estimate_leaves(5.0, 5, &context);
    let light = sums.rows_and_loss_leaves(5);
    let values = |o: &Outputs| o.rows.iter().map(|e| e.value).chain([o.loss.value]).collect::<Vec<f64>>();
    let want: Vec<Vec<f64>> = std::iter::once(&all).chain(&leaves).map(values).collect();
    assert_eq!(light, want);
}

/// A leave-out of `estimate_leaves` is the outputs of the observations without that group (renumbered), to the
/// round-off of the sums' order: the loss, the rows, T per axis and in total.
#[test]
fn the_leave_outs_are_the_outputs_without_the_group() {
    let beta = 0.3;
    let alphas = [[1.0, 2.0], [0.5, 1.5], [3.0, 2.5], [0.2, 1.1]];
    let mut observations = vec![];
    for (g, a) in alphas.iter().enumerate() {
        for &alpha in a {
            observations.push(linear(g, alpha, beta));
        }
        observations.push(Observation { status: Status::Lost, ..linear(g, 0.0, 0.0) });
    }
    let context = Context { hbar_over_mass: 0.5, trap_frequencies: [1.0, 2.0, 0.5] };
    let (all, leaves, _) = estimate_leaves(5.0, &observations, 4, &context);
    assert_eq!(all, estimate(5.0, &observations, 4, &context).0);
    assert_eq!(leaves.len(), 4);
    for (g, leave) in leaves.iter().enumerate() {
        let kept: Vec<Observation> = observations.iter().filter(|o| o.group != g).map(|o| Observation { group: if o.group > g { o.group - 1 } else { o.group }, ..o.clone() }).collect();
        let (want, _) = estimate(5.0, &kept, 3, &context);
        let near = |a: Option<Estimate>, b: Option<Estimate>| match (a, b) {
            (Some(a), Some(b)) => close(a.value, b.value, 1e-12),
            (None, None) => true,
            _ => false,
        };
        assert!(near(Some(leave.loss), Some(want.loss)));
        assert!(leave.rows.iter().zip(&want.rows).all(|(a, b)| near(Some(*a), Some(*b))));
        assert!((0..3).all(|a| near(leave.temperature[a], want.temperature[a])));
        assert!(near(leave.temperature_total, want.temperature_total));
    }
}

/// The shown rows are the held ensemble's density matrix's (spec, the rows): two retained states and one lifted
/// (M = [1; L], L = (0.3, 0.1)), the excited share tied to the state. Two unravellings of the same σ = 1/2 -- the
/// basis states, and (|0⟩ ± |1⟩)/√2 -- read through the estimators give the rows of MσM† over its trace, times the
/// held share, to rounding, and the same in both; the mean of each trajectory's own normalized rows (the old reading)
/// gives neither and differs between them. The rows' SE (the group jackknife of the ratio) against the delta
/// method's on a spread ensemble of 400.
#[test]
fn the_rows_are_the_ensemble_density_matrix_s_whatever_the_unravelling() {
    let lift = [0.3, 0.1];
    let reading = |y: [f64; 2]| {
        let a = lift[0] * y[0] + lift[1] * y[1];
        vec![y[0] * y[0], y[1] * y[1], a * a]
    };
    let ensemble = |ys: &[[f64; 2]]| {
        let mut obs = Vec::new();
        for g in 0..4 {
            for &y in ys {
                obs.push(Observation { group: g, status: Status::Held, rows: reading(y), r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] });
            }
            obs.push(Observation { group: g, status: Status::Lost, rows: vec![], r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] });
        }
        obs
    };
    let context = Context { hbar_over_mass: 1.0, trap_frequencies: [1.0; 3] };
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let (basis, turned) = (ensemble(&[[1.0, 0.0], [0.0, 1.0]]), ensemble(&[[h, h], [h, -h]]));
    // σ = 1/2: MσM† = diag(1/2, 1/2, (0.09 + 0.01)/2), trace 1.05; held 2 of 3.
    let want = [0.5 / 1.05, 0.5 / 1.05, 0.05 / 1.05].map(|x| x * 2.0 / 3.0);
    let old = |obs: &[Observation]| -> Vec<f64> {
        let mut p = vec![0.0; 3];
        for o in obs.iter().filter(|o| o.status == Status::Held) {
            let w: f64 = o.rows.iter().sum();
            for (x, r) in p.iter_mut().zip(&o.rows) {
                *x += r / w / obs.len() as f64;
            }
        }
        p
    };
    for obs in [&basis, &turned] {
        let (out, _) = estimate(1.0, obs, 4, &context);
        for s in 0..3 {
            assert!(close(out.rows[s].value, want[s], 1e-14), "row {s}: {} against {}", out.rows[s].value, want[s]);
        }
        assert!(close(out.rows.iter().map(|e| e.value).sum::<f64>() + out.loss.value, 1.0, 1e-14), "Σ P + L = 1");
    }
    let (ob, ot) = (old(&basis), old(&turned));
    assert!((ob[0] - want[0]).abs() > 1e-2 && (ob[0] - ot[0]).abs() > 1e-2, "the old reading {ob:?} / {ot:?} against {want:?}");
    // A spread ensemble: y = (cos θ, sin θ), θ uniform from a fixed pseudo-random stream (independent draws, as the
    // trajectories are), 100 groups of 4 held and 1 lost.
    let mut obs = Vec::new();
    let mut state = 12345u64;
    for i in 0..500usize {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let theta = (state >> 11) as f64 / (1u64 << 53) as f64 * std::f64::consts::PI;
        let status = if i % 5 == 4 { Status::Lost } else { Status::Held };
        let rows = if status == Status::Held { reading([theta.cos(), theta.sin()]) } else { vec![] };
        obs.push(Observation { group: i / 5, status, rows, r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] });
    }
    let (out, _) = estimate(1.0, &obs, 100, &context);
    let n = obs.len() as f64;
    let held: Vec<&Observation> = obs.iter().filter(|o| o.status == Status::Held).collect();
    let hs = held.len() as f64 / n;
    let beta: f64 = held.iter().map(|o| o.rows.iter().sum::<f64>()).sum::<f64>() / n;
    for s in 0..3 {
        let r = held.iter().map(|o| o.rows[s]).sum::<f64>() / held.iter().map(|o| o.rows.iter().sum::<f64>()).sum::<f64>();
        let p = hs * r;
        assert!(close(out.rows[s].value, p, 1e-13));
        // the influence z_i = A_i·[(h/β)(ρ̃_s − r·w) + r] − P
        let ss: f64 = obs
            .iter()
            .map(|o| {
                let z = if o.status == Status::Held { hs / beta * (o.rows[s] - r * o.rows.iter().sum::<f64>()) + r } else { 0.0 } - p;
                z * z
            })
            .sum();
        let delta = (ss / (n - 1.0) / n).sqrt();
        let jack = out.rows[s].se.unwrap();
        eprintln!("row {s}: jackknife SE {jack:.4e}, delta method {delta:.4e}");
        assert!(close(jack, delta, 0.2), "row {s}: jackknife {jack:e} against the delta method {delta:e}");
    }
}
