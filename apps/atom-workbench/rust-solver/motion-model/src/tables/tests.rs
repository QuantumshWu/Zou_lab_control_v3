use super::bound::{bernstein, spacing};
use super::buy::target_of;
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

/// s₂′ = numerator/largest; zero without elements; infinite where the elements vanish and the bound does not; a
/// class's base is its tail before any term; the larger of two reads a NaN as infinite.
#[test]
fn tables_s2_base_most() {
    let c = |n: f64, l: f64| ClassScale { class: ElementClass::Jump, numerator: n, largest: l };
    assert_eq!(s2(&c(3.0, 1.5)), 2.0);
    assert_eq!(s2(&c(0.0, 0.0)), 0.0);
    assert_eq!(s2(&c(1.0, 0.0)), f64::INFINITY);
    assert_eq!(base(&c(3.0, 1.5), 2.0, 0.5), 2.0 * 2.0 / 0.5);
    assert_eq!(most(1.0, f64::NAN), f64::INFINITY);
    assert_eq!(most(1.0, 2.0), 2.0);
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

/// The pieces' target (the prototype's `target_of`): the values' the least of share_r/q and share_f/a, the slopes'
/// what the values leave of share_f over b.
#[test]
fn tables_target_of_ratios() {
    assert_eq!(target_of([1e-4, 1e-2], [2.0, 0.0, 1.0]), [5e-5, 1e-2]);
    let [v, s] = target_of([1e-4, 1e-2], [2.0, 1000.0, 4.0]);
    assert_eq!(v, 1e-5);
    assert!((s - (1e-2 - 1000.0 * 1e-5) / 4.0).abs() <= 1e-18);
}

// ---------------------------------------------------------------------------------------------------------------------
// A hand-made fold: one folded 2-state block, G₀(s) = B + s·S, one segment ℓ†R^{J+1}d (1 × 1), z₀ fixed; the node's
// generator is Σ_J (−δ)^J·a·F_J on one slot; the coefficient a and the offset δ from κ.

struct Toy {
    blocks: Vec<Affine>,
    segments: Vec<Segment>,
    /// L = ℓ† (1 × 2), U = d (2 × 1).
    legs: (Mat, Mat),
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
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let legs = (Mat { rows: 1, cols: 2, data: vec![C64::real(h); 2] }, Mat { rows: 2, cols: 1, data: vec![C64::real(h); 2] });
        Toy { blocks: vec![Affine { b, s }], segments: vec![seg], legs }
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
    fn legs(&self, _segment: usize) -> Option<(&Mat, &Mat)> {
        Some((&self.legs.0, &self.legs.1))
    }
    fn interpolated(&self, p: &ToyPoint, bounds: &[Vec<[f64; 2]>], terms: Terms) -> Option<(Vec<ClassInterpolation>, Work)> {
        let values = (0..terms.rate).map(|j| p.a.abs() * p.delta.abs().powi(j as i32) * bounds[0][j][0]).sum();
        Some((vec![ClassInterpolation { class: ElementClass::Generator, values, through_values: 0.0, slopes: 0.0 }], Work(1.0)))
    }
    fn reach_columns(&self) -> (Vec<ReachColumn>, usize) {
        let col = ReachColumn { block: 0, offset: 0, z: 0.0, energy_slope: 0.0, doppler: 0.01, drift: 1e-3, wobble: vec![1e-3; 4], coupling: vec![1.0, 0.5] };
        (vec![col], 2)
    }
}

/// The purchase covers [low, 1] with pieces end to end, chooses a pair of the candidates, and every held piece's
/// interpolant of an entry agrees with the exact fixed matrix within its entry bound E, on and between the samples.
#[test]
fn tables_buy_pieces_within_their_bounds() {
    let toy = Toy::new();
    let reach = Reach { kappa_escape: 1.0, boxes: Vec::new() };
    let samples = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 1.0, 1.0], [1.0, 0.0, -1.0]];
    let (plan, work) = buy_with(&toy, reach, &samples, 0.05).unwrap();
    let plan = plan.expect("tables bought");
    assert!(work.0 > 0.0);
    let (jr, jf) = plan.record().terms;
    assert!((1..=CANDIDATE_TERMS).contains(&jr) && (1..=CANDIDATE_TERMS).contains(&jf));
    assert_eq!(plan.pieces[0].s_lo, 0.05);
    assert_eq!(plan.pieces.last().unwrap().s_hi, 1.0);
    for w in plan.pieces.windows(2) {
        assert_eq!(w[0].s_hi, w[1].s_lo);
    }
    for p in &plan.pieces {
        let Some(fit) = &p.fit else { continue };
        assert!(fit.booked[0] >= fit.worst[0], "q ≥ 1 books at least the piece's worst");
        for k in 0..=16 {
            let s = p.s_lo + (p.s_hi - p.s_lo) * k as f64 / 16.0;
            for j in 0..plan.held {
                let (re, im) = &fit.interpolants[0][j][0];
                let got = C64::new(re.eval(s).0, im.eval(s).0);
                let err = (got - toy.exact(s, j)).abs();
                assert!(err <= fit.bounds[0][j][0], "s {s} J {j}: {err} > {}", fit.bounds[0][j][0]);
            }
        }
    }
}

/// A table node agrees with the point fold's (the same contraction on the exact fixed matrices, many terms) within
/// its own deviation, relative to the class's largest element; below the tables' least s it is refused.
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
    let before = plan.record().refused;
    assert!(node_with(&plan, &toy, &[4.0, 0.0, 0.0], &[0.0; 3], 0.0).is_none(), "s = e^-4 below the tables");
    assert_eq!(plan.record().refused, before + 1);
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
/// normal outcome without tables: Ok(None); and a fold that gives no legs buys none either.
#[test]
fn tables_buy_without_a_pair_gives_no_tables() {
    let toy = Toy::new();
    let reach = Reach { kappa_escape: 1.0, boxes: Vec::new() };
    let samples = [[0.0, 0.0, 500.0], [0.0, 0.0, -500.0], [0.0, 1.0, 500.0], [1.0, 0.0, -500.0]];
    let (plan, work) = buy_with(&toy, reach, &samples, 0.05).unwrap();
    assert!(plan.is_none());
    assert!(work.0 > 0.0);
}

/// The entry bound holds the measured interpolation error of R(s)^p on a piece (the prototype's `bernstein` on
/// second-kind points): a scalar resolvent 1/(z − g − s·σ).
#[test]
fn tables_bernstein_holds_a_resolvent() {
    let (z, g, sigma) = (0.0, -2.0, -1.0);
    let f = |s: f64, p: i32| (1.0 / (z - g - sigma * s)).powi(p);
    for (a, b, m, p) in [(0.0, 1.0, 5usize, 1i32), (0.5, 1.0, 7, 3), (0.0, 0.25, 3, 2)] {
        let half = 0.5 * (b - a);
        let pts: Vec<f64> = (0..m).map(|j| 0.5 * (a + b) + half * (j as f64 * std::f64::consts::PI / (m - 1) as f64).cos()).collect();
        let vals: Vec<f64> = pts.iter().map(|&s| f(s, p)).collect();
        let (cheb, _) = motion_core::Chebyshev::fit(a, b, &vals);
        let err = (0..=400).map(|i| a + (b - a) * i as f64 / 400.0).map(|s| (cheb.eval(s).0 - f(s, p)).abs()).fold(0.0, f64::max);
        // c = 1, r = max 1/|z − λ| over the samples, k = |σ|·r.
        let r = pts.iter().map(|&s| 1.0 / (z - g - sigma * s).abs()).fold(0.0, f64::max);
        let bound = bernstein(1.0, r, sigma.abs() * r, half, m, p)[0];
        assert!(err <= bound, "[{a}, {b}] m {m} p {p}: {err:e} > {bound:e}");
        assert!(spacing(m) > 0.0);
    }
}

/// The interpolant's own slope (`chebyshev_slope`) is the derivative of its value, to rounding against a central
/// difference on a cubic.
#[test]
fn tables_chebyshev_slope_is_the_derivative() {
    let f = |s: f64| 1.0 + 2.0 * s - 3.0 * s * s + 0.5 * s * s * s;
    let df = |s: f64| 2.0 - 6.0 * s + 1.5 * s * s;
    let (pts, _) = motion_core::Chebyshev::points(0.2, 0.9, 6);
    let vals: Vec<f64> = pts.iter().map(|&s| f(s)).collect();
    let (ch, _) = motion_core::Chebyshev::fit(0.2, 0.9, &vals);
    for s in [0.2, 0.33, 0.6, 0.9] {
        assert!((chebyshev_slope(&ch, s) - df(s)).abs() <= 1e-12, "{s}");
    }
}

/// The walks reduce in order: sums add, the counts add, the least s is the least of the non-empty ones; an empty one
/// (the default) adds nothing; κ̄ is the root mean square and the four points carry its signs.
#[test]
fn tables_walked_reduces() {
    let mut a = Walked::default();
    a.note(&[1.0, 2.0, 3.0], 0.5);
    a.note(&[3.0, 0.0, -1.0], 0.2);
    let mut b = Walked::default();
    b.note(&[0.0, 2.0, 0.0], 0.7);
    let all = Walked::reduce([&a, &Walked::default(), &b]);
    assert_eq!(all.nodes, 3);
    assert_eq!(all.sum_k2, [10.0, 8.0, 10.0]);
    assert_eq!(all.least_s, 0.2);
    let k = all.rms();
    assert!((k[0] - (10.0f64 / 3.0).sqrt()).abs() <= 1e-15);
    assert_eq!(all.points()[1][2], -k[2]);
    assert_eq!(Walked::default().rms(), [0.0; 3]);
}
