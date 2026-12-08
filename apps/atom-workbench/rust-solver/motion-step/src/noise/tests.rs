use super::*;
use motion_atom::Quadratic;

/// One plane-wave channel √Γ·e^{ikx} on one state: its layout, its jump element and gradient.
fn plane(gamma: f64, k: f64) -> (ChannelLayout, Vec<C64>, Vec<[C64; 3]>) {
    let l = C64::real(gamma.sqrt());
    (ChannelLayout::single(0, 2, None, vec![(0, 0, 0, 0)]), vec![l], vec![[C64::new(0.0, k) * l, C64::ZERO, C64::ZERO]])
}

/// The diffusion of `plane` at phase 1.
fn plane_diffusion(gamma: f64, k: f64, classes: &[Class]) -> (Mat3, Vec3, f64) {
    let (layout, values, gradients) = plane(gamma, k);
    diffusion(&layout, (&values, &gradients), &[C64::ONE], classes, &[C64::real(0.7)], (&[], &[]))
}

#[test]
fn a_plane_wave_s_jumps_carry_its_whole_absorption() {
    let (gamma, k) = (6.0, 8.0);
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 2.0 * k }];
    let (c, f, _) = plane_diffusion(gamma, k, &classes);
    for row in c {
        for v in row {
            assert!(v.abs() < 1e-12 * gamma * k * k, "{c:?}");
        }
    }
    assert!(f.iter().all(|v| v.abs() < 1e-12));
    // A bound below one photon's: the step carries the rest of the mean, and of the second moment.
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 0.5 * k }];
    let (c, f, _) = plane_diffusion(gamma, k, &classes);
    assert!((f[0] - 0.5 * k * gamma).abs() < 1e-12);
    assert!((c[0][0] - 0.75 * k * k * gamma).abs() < 1e-10);
}

#[test]
fn the_factor_reproduces_the_rate_and_drops_null_directions() {
    let rate = [[4.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let (l, _) = factor(&rate, 4.0, 10);
    for a in 0..3 {
        for b in 0..3 {
            let llt: f64 = (0..3).map(|c| l[a][c] * l[b][c]).sum();
            assert!((llt - rate[a][b]).abs() < 1e-14);
        }
    }
    // Rounding-sized pivots are no direction.
    let (l, _) = factor(&[[1.0, 0.0, 0.0], [0.0, 1e-18, 0.0], [0.0, 0.0, -1e-18]], 1.0, 10);
    assert_eq!((l[1][1], l[2][2], l[2][1]), (0.0, 0.0, 0.0));
}

#[test]
fn spreading_is_the_identity_in_free_flight() {
    let reference = Reference {
        p: [0.0; 3],
        potential: Quadratic::default(),
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        curvatures: [0.0; 3],
        gradients: [0.0; 3],
    };
    let (push, shift) = spreading(&reference, 1.0, 0.5, &[1.0, 2.0, 3.0], &[-1.0, 0.5, 0.0]);
    assert_eq!(push, [1.0, 2.0, 3.0]);
    assert!(shift.iter().zip([-1.0, 0.5, 0.0]).all(|(a, b)| (a - b).abs() < 1e-15));
}

/// The diffusion pass as first written, number by number in the scalar operators (the reference the vector passes
/// must equal bit for bit).
fn diffusion_by_numbers(layout: &ChannelLayout, jumps: (&[C64], &[[C64; 3]]), phases: &[C64], classes: &[Class], x: &[C64]) -> (Mat3, Vec3, f64) {
    let n = x.len();
    let (values, gradients) = jumps;
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let (mut c2, mut drift) = ([[0.0f64; 3]; 3], [0.0; 3]);
    let mut srcs: Vec<((usize, Option<usize>, Option<usize>), f64, [f64; 3])> = Vec::new();
    for o in 0..layout.count() {
        let (source, _, list) = layout.elements(o);
        let mut u = vec![vec![C64::ZERO; n]; 4];
        for &(j, slot, b, a) in list {
            let t = phases[slot as usize] * x[a as usize];
            let (j, b) = (j as usize, b as usize);
            u[0][b] = u[0][b].mul_add(t, values[j]);
            for w in 0..3 {
                u[1 + w][b] = u[1 + w][b].mul_add(t, gradients[j][w]);
            }
        }
        let (mut r, mut m) = (0.0, [0.0; 3]);
        for p in 0..n {
            r += u[0][p].norm_sqr();
            for i in 0..3 {
                m[i] += (u[0][p].conj() * u[1 + i][p]).im;
                for j in i..3 {
                    c2[i][j] += (u[1 + i][p].conj() * u[1 + j][p]).re / norm;
                }
            }
        }
        let k = srcs.iter().position(|q| q.0 == source).unwrap_or_else(|| {
            srcs.push((source, 0.0, [0.0; 3]));
            srcs.len() - 1
        });
        srcs[k].1 += r;
        for i in 0..3 {
            srcs[k].2[i] += m[i];
        }
    }
    for i in 0..3 {
        for j in 0..i {
            c2[i][j] = c2[j][i];
        }
    }
    let mut scale = (0..3).map(|a| c2[a][a].abs()).fold(0.0_f64, larger);
    for &((class, _, _), r, m) in srcs.iter() {
        if r == 0.0 {
            continue;
        }
        let (r, m) = (r / norm, m.map(|v| v / norm));
        let mut k = m.map(|v| v / r);
        let size = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
        let cap = classes[class].absorbed;
        if size > cap {
            k = k.map(|v| v * cap / size);
        }
        for i in 0..3 {
            drift[i] += m[i] - r * k[i];
            for j in 0..3 {
                c2[i][j] -= r * k[i] * k[j];
                scale = scale.max(r * k[i] * k[i]);
            }
        }
    }
    (c2, drift, scale)
}

/// The diffusion pass equals `diffusion_by_numbers` bit for bit, on random channels of any size: states 1 to 13, two
/// classes, one split into parts, elements landing on any state, several on one.
#[test]
fn the_diffusion_pass_is_the_scalar_sums_bit_for_bit() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 3.0 }, Class { wave_number: 7.9, spread: 0.1, absorbed: 30.0 }];
    for n in [1usize, 2, 3, 5, 8, 13] {
        let slots = 3;
        let x: Vec<C64> = (0..n).map(|_| C64::new(next(), next())).collect();
        let phases: Vec<C64> = (0..slots).map(|_| C64::new(next(), next())).collect();
        let mut channels = Vec::new();
        let mut values = Vec::new();
        let mut gradients = Vec::new();
        for (c, (class, part)) in [(0, None), (1, Some(0)), (1, Some(1)), (0, None), (1, Some(0))].into_iter().enumerate() {
            let mut list = Vec::new();
            for _ in 0..(2 * n + c) {
                let pick = |v: f64| (((v + 0.5) * n as f64) as usize).min(n - 1) as u16;
                list.push((values.len() as u32, (((next() + 0.5) * slots as f64) as u32).min(slots as u32 - 1), pick(next()), pick(next())));
                values.push(C64::new(next(), next()));
                gradients.push([C64::new(next(), next()), C64::new(next(), next()), C64::new(next(), next())]);
            }
            channels.push(((class, c % 3, part), list));
        }
        let layout = ChannelLayout::of_channels(channels);
        let got = diffusion(&layout, (&values, &gradients), &phases, &classes, &x, (&[], &[]));
        let want = diffusion_by_numbers(&layout, (&values, &gradients), &phases, &classes, &x);
        let bits = |(c, f, s): (Mat3, Vec3, f64)| (c.map(|r| r.map(f64::to_bits)), f.map(f64::to_bits), s.to_bits());
        assert_eq!(bits(got), bits(want), "n {n}");
    }
}

/// The element and state passes (`gather`, `moments`, vectors where the build has AVX2) equal their number-by-number
/// forms bit for bit, the sums carried in from earlier channels included.
#[test]
fn the_passes_are_their_numbers() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for n in [1usize, 4, 7] {
        let (mut u, mut v) = (vec![0.0; 8 * n], vec![0.0; 8 * n]);
        for _ in 0..3 * n {
            let b = (((next() + 0.5) * n as f64) as usize).min(n - 1);
            let (t, value) = (C64::new(next(), next()), C64::new(next(), next()));
            let g = [C64::new(next(), next()), C64::new(next(), next()), C64::new(next(), next())];
            gather(&mut u[8 * b..8 * b + 8], t, value, &g);
            gather_by_numbers(&mut v[8 * b..8 * b + 8], t, value, &g);
        }
        assert_eq!(u.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        let start: [f64; 6] = std::array::from_fn(|_| next());
        let (mut a, mut b) = (start, start);
        let norm = 0.37 + next().abs();
        let (ra, ma) = moments(&u, n, norm, &mut a);
        let (rb, mb) = moments_by_numbers(&u, n, norm, &mut b);
        assert_eq!((ra.to_bits(), ma.map(f64::to_bits), a.map(f64::to_bits)), (rb.to_bits(), mb.map(f64::to_bits), b.map(f64::to_bits)), "n {n}");
    }
}
