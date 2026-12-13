use super::*;

/// A single Gaussian beam along z, its focus at the origin: V = −B·e^{−2ρ²/(w₀²(1+s²))}/(1 + s²), s = z/z_R.
struct Beam {
    depth: f64,
    waist: f64,
    rayleigh: f64,
    hbar_over_mass: f64,
}

impl Beam {
    fn value(&self, r: &Vec3) -> f64 {
        let s2 = (r[2] / self.rayleigh).powi(2);
        let rho2 = r[0] * r[0] + r[1] * r[1];
        -self.depth * (-2.0 * rho2 / (self.waist * self.waist * (1.0 + s2))).exp() / (1.0 + s2)
    }
}

impl Well for Beam {
    fn potential(&self, r: &Vec3) -> (f64, Vec3) {
        let h = 1e-6;
        let gradient = std::array::from_fn(|i| {
            let (mut up, mut down) = (*r, *r);
            up[i] += h;
            down[i] -= h;
            (self.value(&up) - self.value(&down)) / (2.0 * h)
        });
        (self.value(r), gradient)
    }
    fn trap(&self) -> (Vec3, Mat3, Vec3) {
        let curvatures = [4.0 * self.depth / (self.waist * self.waist), 4.0 * self.depth / (self.waist * self.waist), 2.0 * self.depth / (self.rayleigh * self.rayleigh)];
        ([0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], curvatures.map(|l| (self.hbar_over_mass * l).sqrt()))
    }
    fn envelope(&self) -> Envelope {
        Envelope {
            beams: vec![EnvelopeBeam { frame: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], focus: [0.0; 3], waist: self.waist, rayleigh: self.rayleigh }],
            bound: self.depth,
        }
    }
}

fn beam() -> Beam {
    // Rb87's ħ/m; a 1 mK-deep tweezer of 1 µm waist.
    Beam { depth: KT_PER_UK * 1000.0, waist: 1.0, rayleigh: 3.6, hbar_over_mass: 7.307e-4 }
}

/// The draws of a deep well (200 k_BT) hold the Boltzmann momenta: (ħ/m)⟨κ_a²⟩ = k_BT·s_a² (the Wigner scale) to
/// the statistics of 4096 draws, every draw bound; the trajectories are numbered group·GROUP + member.
#[test]
fn deep_well_draws_hold_the_boltzmann_momenta() {
    let well = beam();
    let t = 5.0;
    let kt = KT_PER_UK * t;
    let components = [Component { state: 3, weight: 1.0, well: &well }];
    let (_, _, frequencies) = well.trap();
    let mut sums = [0.0; 3];
    let mut n = 0.0_f64;
    for g in 0..512 {
        let (starts, work) = draw_group(11, g, &components, t, well.hbar_over_mass);
        assert!(work.0 > 0.0 && starts.len() == GROUP);
        for (m, s) in starts.iter().enumerate() {
            assert_eq!((s.trajectory, s.state), (g * GROUP as u64 + m as u64, 3));
            for a in 0..3 {
                sums[a] += well.hbar_over_mass * s.kappa[a] * s.kappa[a];
            }
            n += 1.0;
        }
    }
    for a in 0..3 {
        let half = 0.5 * frequencies[a] / kt;
        let expected = kt * half / half.tanh();
        let error = (2.0 / n).sqrt();
        assert!((sums[a] / n / expected - 1.0).abs() < 4.0 * error, "axis {a}: {} against {expected}", sums[a] / n);
    }
}

/// A group is a pure function of (seed, group): the same twice, another group or seed another draw.
#[test]
fn a_group_is_reproducible() {
    let well = beam();
    let components = [Component { state: 0, weight: 1.0, well: &well }];
    let a = draw_group(5, 2, &components, 20.0, well.hbar_over_mass).0;
    assert_eq!(a, draw_group(5, 2, &components, 20.0, well.hbar_over_mass).0);
    assert_ne!(a, draw_group(5, 3, &components, 20.0, well.hbar_over_mass).0);
    assert_ne!(a, draw_group(6, 2, &components, 20.0, well.hbar_over_mass).0);
}

/// The kept momenta against their defining integral by the midpoint rule, both branches (k below and above s + 1).
#[test]
fn the_kept_momenta_are_their_integral() {
    for (s, y, k) in [(1.5, 3.0, 1.0), (1.5, 6.0, 4.0), (2.5, 5.0, 4.5), (1.5, 1e-3, 1e-3)] {
        let steps = 200_000;
        let h = k / steps as f64;
        let integral: f64 = (0..steps)
            .map(|i| {
                let q = (i as f64 + 0.5) * h;
                ((y - q).exp() - 1.0) * q.powf(s - 1.0)
            })
            .sum::<f64>()
            * h
            / gamma(s);
        let value = kept(s, y, k, 0.0).0;
        assert!((value / integral - 1.0).abs() < 1e-5, "{s} {y} {k}: {value} {integral}");
    }
}

#[test]
fn stratification_keeps_endpoint_bins_inside_their_own_stratum() {
    for i in 0..GROUP {
        for u in [2f64.powi(-54), 0.5, 1.0f64.next_down()] {
            let draw = stratified(i, u);
            assert!(draw > i as f64 / GROUP as f64 && draw < (i + 1) as f64 / GROUP as f64);
            assert!((1.0 - draw).powf(-0.5).is_finite());
        }
        assert_eq!(stratified(i, 0.5), (i as f64 + 0.5) / GROUP as f64);
    }
}
