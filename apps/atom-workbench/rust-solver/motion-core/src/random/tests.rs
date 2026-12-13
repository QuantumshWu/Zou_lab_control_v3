use super::*;

/// Philox4x32-10's known answers (Random123's kat_vectors).
#[test]
fn random_philox_known_answers() {
    assert_eq!(philox([0; 4], [0; 2]), [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);
    assert_eq!(philox([u32::MAX; 4], [u32::MAX; 2]), [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]);
    assert_eq!(philox([0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344], [0xa409_3822, 0x299f_31d0]), [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]);
}

/// A stream is a pure function of (seed, purpose, trajectory): the same triple draws the same numbers; another
/// purpose, event, trajectory (either word) or seed draws others.
#[test]
fn random_streams_are_pure_and_distinct() {
    let draw = |seed, purpose, trajectory| {
        let mut s = Stream::new(seed, purpose, trajectory);
        (0..9).map(|_| s.next_u32()).collect::<Vec<u32>>()
    };
    let base = draw(3, Purpose::Jump(5), 11);
    assert_eq!(base, draw(3, Purpose::Jump(5), 11));
    for other in [
        draw(3, Purpose::Jump(6), 11),
        draw(3, Purpose::Jump(5), 12),
        draw(3, Purpose::Jump(5), 11 + (1 << 32)),
        draw(4, Purpose::Jump(5), 11),
        draw(3, Purpose::Brownian(5), 11),
        draw(3, Purpose::Bridge(5.0), 11),
        draw(3, Purpose::Place(5.0), 11),
        draw(3, Purpose::Initial, 11),
    ] {
        assert_ne!(base, other);
    }
    assert_ne!(draw(3, Purpose::Bridge(5.0), 11), draw(3, Purpose::Place(5.0), 11));
}

/// Uniforms lie in the open (0, 1) with mean ½ and variance 1/12; normals have mean 0 and variance 1 (within five
/// standard errors over 2·10⁵ draws).
#[test]
fn random_uniform_and_normal_moments() {
    let mut s = Stream::new(1, Purpose::Initial, 0);
    let count = 200_000;
    let (mut m1, mut m2) = (0.0, 0.0);
    for _ in 0..count {
        let u = s.uniform();
        assert!(u > 0.0 && u < 1.0);
        m1 += u;
        m2 += u * u;
    }
    let mean = m1 / count as f64;
    let var = m2 / count as f64 - mean * mean;
    assert!((mean - 0.5).abs() <= 5.0 * (1.0f64 / 12.0 / count as f64).sqrt(), "{mean}");
    assert!((var - 1.0 / 12.0).abs() <= 5.0 * (1.0f64 / 180.0 / count as f64).sqrt(), "{var}");
    let (mut n1, mut n2) = (0.0, 0.0);
    for _ in 0..count {
        let z = s.normal();
        n1 += z;
        n2 += z * z;
    }
    let (mean, var) = (n1 / count as f64, n2 / count as f64);
    assert!(mean.abs() <= 5.0 / (count as f64).sqrt() && (var - 1.0).abs() <= 5.0 * (2.0 / count as f64).sqrt(), "{mean} {var}");
}

#[test]
fn both_extreme_uniform_bins_are_open() {
    let mut stream = Stream::new(0, Purpose::Initial, 0);
    stream.buffer = [0, 0, u32::MAX, u32::MAX];
    stream.used = 0;
    assert_eq!(stream.uniform(), 2f64.powi(-54));
    let last = stream.uniform();
    assert_eq!(last.to_bits(), 1.0_f64.to_bits() - 1);
    assert!(last.ln() < 0.0);
}
