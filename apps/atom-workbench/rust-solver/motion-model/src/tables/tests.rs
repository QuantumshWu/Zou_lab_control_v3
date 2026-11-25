use super::lay::{lay, points_needed, Lay};
use super::reach::reach_with;
use super::*;

// ---------------------------------------------------------------------------------------------------------------------
// The bounds' formulas.

/// The tail ‖R‖·s₂′·ρⁿ/(1 − ρ), infinite at ρ ≥ 1 or an infinite norm.
#[test]
fn tables_tail_formula() {
    assert_eq!(tail(2.0, 0.5, 0.5, 3), 2.0 * 0.5 * 0.125 / 0.5);
    assert_eq!(tail(2.0, 0.5, 1.0, 3), f64::INFINITY);
    assert_eq!(tail(f64::INFINITY, 0.5, 0.1, 3), f64::INFINITY);
    assert_eq!(tail(1.0, 0.0, 0.1, 0), 0.0);
}

/// ε_p = x/(1 − x), infinite at x ≥ 1.
#[test]
fn tables_epsilon_formula() {
    assert_eq!(epsilon(0.25), 0.25 / 0.75);
    assert_eq!(epsilon(0.0), 0.0);
    assert_eq!(epsilon(1.0), f64::INFINITY);
}

/// The least J within the share; none when no J the table holds is.
#[test]
fn tables_least_terms() {
    let tails = [1.0, 0.1, 0.01, 0.001];
    assert_eq!(least_terms(|j| tails[j - 1], 0.05, 4), Some(3));
    assert_eq!(least_terms(|j| tails[j - 1], 2.0, 4), Some(1));
    assert_eq!(least_terms(|j| tails[j - 1], 1e-4, 4), None);
}

/// s₂′ = numerator/largest; zero without elements; infinite where the elements vanish and the bound does not.
#[test]
fn tables_s2_scale() {
    let c = |n: f64, l: f64| ClassScale { class: ElementClass::Jump, numerator: n, largest: l };
    assert_eq!(s2(&c(3.0, 1.5)), 2.0);
    assert_eq!(s2(&c(0.0, 0.0)), 0.0);
    assert_eq!(s2(&c(1.0, 0.0)), f64::INFINITY);
}

/// A side's deviation is the largest tail base·ρⁿ over the value classes, plus the interpolation booked, plus the
/// largest ΔG part base·ε_p (base = ‖R‖·s₂′/(1 − ρ)); gradient classes take no part; a NaN is infinite.
#[test]
fn tables_side_deviation_parts() {
    let a = ClassScale { class: ElementClass::Generator, numerator: 2.0, largest: 1.0 };
    let b = ClassScale { class: ElementClass::Jump, numerator: 1.0, largest: 1.0 };
    let g = ClassScale { class: ElementClass::GeneratorGradient, numerator: 9.0, largest: 1.0 };
    let base = 3.0 * 2.0 / (1.0 - 0.5);
    let want = base * 0.25 + 1e-3 + base * 1e-4;
    let got = side_deviation(&[a, b, g], 3.0, 0.5, 2, 1e-3, 1e-4);
    assert!((got - want).abs() <= 1e-15 * want, "{got} vs {want}");
    let nan = ClassScale { class: ElementClass::Lift, numerator: f64::NAN, largest: 1.0 };
    assert_eq!(side_deviation(&[a, nan], 3.0, 0.5, 2, 0.0, 0.0), f64::INFINITY);
    assert!(ElementClass::Lift.is_rate() && !ElementClass::JumpGradient.is_rate());
}

/// W = w·max_l (E_l² − A_l²)^{−(1 + 1/2p)}: grows with work and deviation, infinite at a deviation reaching its
/// target.
#[test]
fn tables_weight_rule() {
    let power = -(1.0 + 1.0 / (2.0 * ORDER as f64));
    let w = weight(10.0, 0.01, 0.0);
    let want = 10.0 * (POPULATION_TARGET.powi(2) - 1e-4).powf(power).max((TEMPERATURE_TARGET.powi(2)).powf(power));
    assert!((w - want).abs() <= 1e-12 * want);
    assert!(weight(20.0, 0.01, 0.0) > w && weight(10.0, 0.02, 0.0) > w);
    assert_eq!(weight(1.0, POPULATION_TARGET, 0.0), f64::INFINITY);
    assert_eq!(weight(1.0, 0.0, TEMPERATURE_TARGET), f64::INFINITY);
}

/// The piece verdict: void at a finite r_p with x ≥ 1, or a piece not held whose ratio stopped falling; kept when
/// held within the share; else halved.
#[test]
fn tables_lay_verdicts() {
    assert_eq!(lay(1.0, 1.0, 0.0, 1e-3, true), Lay::Void);
    assert_eq!(lay(1.0, 0.5, 1e-4, 1e-3, false), Lay::Keep);
    assert_eq!(lay(1.0, 0.5, 1e-2, 1e-3, true), Lay::Halve);
    assert_eq!(lay(f64::INFINITY, 0.0, 0.0, 1e-3, true), Lay::Halve);
    assert_eq!(lay(f64::INFINITY, 0.0, 0.0, 1e-3, false), Lay::Void);
    assert_eq!(lay(1.0, 0.5, 1e-2, 1e-3, false), Lay::Void);
}

/// The points: the least n with 4Mρ⁻ⁿ/(ρ − 1) ≤ share, none without an ellipse, two for a constant.
#[test]
fn tables_points_needed() {
    let (t, m, share) = (3.0_f64, 8.0, 1e-6);
    let rho = t + (t * t - 1.0).sqrt();
    let n = points_needed(t, m, share);
    let bound = |n: f64| 4.0 * m * rho.powf(-n) / (rho - 1.0);
    assert!(bound(n) <= share && bound(n - 1.0) > share, "{n}");
    assert_eq!(points_needed(1.0, m, share), f64::INFINITY);
    assert_eq!(points_needed(f64::INFINITY, m, share), 2.0);
    assert!(points_needed(6.0, m, share) < n);
}

// ---------------------------------------------------------------------------------------------------------------------
// A hand-made fold: one folded 2-state block, G₀(s) = B + s·S, one segment ℓ†R^{J+1}d (1 × 1), z₀ fixed; the node's
// generator is Σ_J (−δ)^J·a·F_J on one slot; the coefficient a and the offset δ from κ.

struct Toy {
    blocks: Vec<Affine>,
    segments: Vec<Segment>,
}

struct ToyPoint {
    s: f64,
    delta: f64,
    a: C64,
}

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

impl Toy {
    fn new() -> Toy {
        let b = Mat { rows: 2, cols: 2, data: vec![c(-3.0, -0.5), c(0.4, 0.0), c(0.4, 0.0), c(-5.0, -0.3)] };
        let s = Mat { rows: 2, cols: 2, data: vec![c(-1.0, 0.0), c(0.2, 0.0), c(0.2, 0.0), c(-0.6, 0.0)] };
        let seg = Segment { block: 0, columns: vec![(0.0, 0.0)], column_offset: 0.0, rows: 1, cols: 1, hermitian_half: false, class: ElementClass::Generator, leg_row_norms: vec![1.0] };
        Toy { blocks: vec![Affine { b, s }], segments: vec![seg] }
    }
    /// ℓ†R^{J+1}d with ℓ = d = (1, 1)/√2, by repeated solves.
    fn exact(&self, s: f64, j: usize) -> C64 {
        let blk = &self.blocks[0];
        let mut a = Mat { rows: 2, cols: 2, data: (0..4).map(|k| -(blk.b.data[k] + blk.s.data[k] * s)).collect() };
        a.data[0] += C64::real(self.segments[0].z(0, s));
        a.data[3] += C64::real(self.segments[0].z(0, s));
        let (lu, _) = Lu::factor(&a).unwrap();
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let mut v = Mat { rows: 2, cols: 1, data: vec![C64::real(h), C64::real(h)] };
        for _ in 0..=j {
            v = lu.solve(&v).0;
        }
        (v.data[0] + v.data[1]) * h
    }
}

impl Tabled for Toy {
    type Point = ToyPoint;
    fn blocks(&self) -> &[Affine] {
        &self.blocks
    }
    fn segments(&self) -> &[Segment] {
        &self.segments
    }
    fn fixed_at(&self, s: f64, terms: usize) -> Result<(Fixed, Work), String> {
        Ok((Fixed { terms, matrices: vec![(0..terms).map(|j| vec![self.exact(s, j)]).collect()], slopes: vec![vec![vec![C64::ZERO]; terms]] }, Work(1.0)))
    }
    fn point(&self, r: &Vec3, kappa: &Vec3, _t: f64) -> Result<(ToyPoint, Work), String> {
        let s = (-(r[0] * r[0] + r[1] * r[1]) / 4.0).exp();
        Ok((ToyPoint { s, delta: 0.05 * kappa[2], a: c(0.8, 0.1) }, Work(1.0)))
    }
    fn intensity(&self, p: &ToyPoint) -> f64 {
        p.s
    }
    fn largest_offset(&self, p: &ToyPoint) -> f64 {
        p.delta.abs()
    }
    fn scales(&self, p: &ToyPoint, fixed: &dyn FixedSource) -> (Vec<ClassScale>, Work) {
        let largest = (p.a * fixed.matrix(0, 0)[0]).abs();
        (vec![ClassScale { class: ElementClass::Generator, numerator: p.a.abs(), largest }], Work(1.0))
    }
    fn contract(&self, p: &ToyPoint, fixed: &dyn FixedSource, terms: Terms) -> Result<Node, String> {
        let mut node = Node::empty([0.0; 3], [0.0; 3], 0.0, 1, vec![0.0], 1);
        let mut g = C64::ZERO;
        let mut power = 1.0;
        for j in 0..terms.rate {
            g += p.a * fixed.matrix(0, j)[0] * power;
            power *= -p.delta;
        }
        node.elements[0] = g;
        node.work = Work(terms.rate as f64);
        Ok(node)
    }
    fn residual(&self, _a: f64, _b: f64) -> (Residual, Work) {
        (Residual { delta_g: 1e-9, gradient: 0.0 }, Work(1.0))
    }
    fn reach_columns(&self) -> (Vec<ReachColumn>, usize) {
        let col = ReachColumn { block: 0, offset: 0, z: 0.0, energy_slope: 0.0, doppler: 0.01, drift: 1e-3, wobble: vec![1e-3; 4], coupling: vec![1.0, 0.5] };
        (vec![col], 2)
    }
}

/// The purchase covers [0, 1] with pieces end to end, chooses a pair of the candidates, and every held piece's
/// interpolants agree with the exact fixed matrices within the tolerance (the laying share ÷ the samples' largest
/// base) times ‖R‖^{J+1}.
#[test]
fn tables_buy_lays_pieces_within_share() {
    let toy = Toy::new();
    let reach = Reach { kappa_escape: 1.0, boxes: Vec::new() };
    let samples = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 1.0, 1.0], [1.0, 0.0, -1.0]];
    let (plan, work) = buy_with(&toy, reach, &samples, 0.05).unwrap();
    let plan = plan.expect("tables bought");
    assert!(work.0 > 0.0);
    let (jr, jf) = plan.record().terms;
    assert!((1..=CANDIDATE_TERMS).contains(&jr) && (1..=CANDIDATE_TERMS).contains(&jf));
    assert_eq!(plan.pieces[0].s_lo, 0.0);
    assert_eq!(plan.pieces.last().unwrap().s_hi, 1.0);
    for w in plan.pieces.windows(2) {
        assert_eq!(w[0].s_hi, w[1].s_lo);
    }
    let share = plan.record().shares.0.min(plan.record().shares.1) / plan.measure;
    for p in &plan.pieces {
        let Some(fit) = &p.fit else { continue };
        for k in 0..=8 {
            let s = p.s_lo + (p.s_hi - p.s_lo) * k as f64 / 8.0;
            for j in 0..plan.held {
                let (re, im) = &fit.interpolants[0][j][0];
                let got = C64::new(re.eval(s).0, im.eval(s).0);
                let err = (got - toy.exact(s, j)).abs();
                assert!(err <= share * fit.r_p.powi(j as i32 + 1), "s {s} J {j}: {err}");
            }
        }
    }
}

/// A table node agrees with the point fold's (the same contraction on the exact fixed matrices, many terms) within
/// its own deviation, relative to the class's largest element.
#[test]
fn tables_node_within_its_deviation() {
    let toy = Toy::new();
    let reach = Reach { kappa_escape: 1.0, boxes: Vec::new() };
    let samples = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 1.0, 1.0], [1.0, 0.0, -1.0]];
    let plan = buy_with(&toy, reach, &samples, 0.05).unwrap().0.expect("tables bought");
    for (r, kz) in [([0.0, 0.0, 0.0], 0.7), ([1.0, 0.5, 0.0], -1.3), ([2.0, 1.0, 0.0], 0.2)] {
        let (node, work) = node_with(&plan, &toy, &r, &[0.0, 0.0, kz], 0.0).expect("a held piece");
        assert_eq!(work, node.work());
        let (p, _) = toy.point(&r, &[0.0, 0.0, kz], 0.0).unwrap();
        let (exact, _) = toy.fixed_at(p.s, 40).unwrap();
        let truth = toy.contract(&p, &exact, Terms { rate: 40, friction: 40 }).unwrap();
        let err = (node.generator(0)[0] - truth.generator(0)[0]).abs() / truth.generator(0)[0].abs();
        assert!(err <= node.deviation().x_pop, "{err} vs {:?}", node.deviation());
    }
}

/// The reach's boxes cover [0, 1] and every amplitude bound holds the exact |R(s)·X| at points of its box.
#[test]
fn tables_reach_bounds_amplitudes() {
    let toy = Toy::new();
    let (reach, _) = reach_with(&toy, 1.0).unwrap();
    assert_eq!(reach.boxes[0].s_lo, 0.0);
    assert_eq!(reach.boxes.last().unwrap().s_hi, 1.0);
    for b in &reach.boxes {
        assert!((b.kappa_max - b.s_hi.sqrt()).abs() <= 1e-15);
        for k in 0..=4 {
            let s = b.s_lo + (b.s_hi - b.s_lo) * k as f64 / 4.0;
            let blk = &toy.blocks[0];
            let a = Mat { rows: 2, cols: 2, data: (0..4).map(|i| -(blk.b.data[i] + blk.s.data[i] * s)).collect() };
            let (lu, _) = Lu::factor(&a).unwrap();
            let x = Mat { rows: 2, cols: 1, data: vec![C64::real(1.0), C64::real(0.5)] };
            let (m, _) = lu.solve(&x);
            for i in 0..2 {
                assert!(m.data[i].abs() <= b.amplitude_bounds[i], "s {s}: {} > {}", m.data[i].abs(), b.amplitude_bounds[i]);
            }
        }
    }
}

/// Where no pair of terms keeps the deviation within the targets (here ρ ≥ 1 at every sample), the purchase is a
/// normal outcome without tables: Ok(None).
#[test]
fn tables_buy_without_a_pair_gives_no_tables() {
    let toy = Toy::new();
    let reach = Reach { kappa_escape: 1.0, boxes: Vec::new() };
    let samples = [[0.0, 0.0, 500.0], [0.0, 0.0, -500.0], [0.0, 1.0, 500.0], [1.0, 0.0, -500.0]];
    let (plan, work) = buy_with(&toy, reach, &samples, 0.05).unwrap();
    assert!(plan.is_none());
    assert!(work.0 > 0.0);
}
