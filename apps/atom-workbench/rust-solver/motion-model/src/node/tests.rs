use super::*;

fn mat(n: usize, f: impl Fn(usize, usize) -> C64) -> Mat {
    Mat { rows: n, cols: n, data: (0..n * n).map(|k| f(k / n, k % n)).collect() }
}

fn channel(class: usize, parts: Vec<(usize, Mat)>) -> Channel {
    let n = parts[0].1.rows;
    Channel {
        class,
        axis: 0,
        components: parts
            .into_iter()
            .map(|(slot, value)| ChannelPart { slot, value, gradient: [mat(n, |_, _| C64::ZERO), mat(n, |_, _| C64::ZERO), mat(n, |_, _| C64::ZERO)] })
            .collect(),
    }
}

/// The flat layout: slot k's generator at [k·n², (k+1)·n²), axis i's gradient on slot k after every slot's generator
/// and the earlier axes; each accessor reads exactly its range.
#[test]
fn node_layout_accessors() {
    let mut node = Node::empty([0.0; 3], [0.0; 3], 0.0, 2, vec![0.0, 1.5, -1.5], 4);
    assert_eq!(node.dimension(), 2);
    assert_eq!(node.beats(), &[0.0, 1.5, -1.5]);
    assert_eq!(node.elements.len(), 4 * 3 * 4);
    for (k, e) in node.elements.iter_mut().enumerate() {
        *e = C64::new(k as f64, 0.0);
    }
    assert_eq!(node.elements_of(2), 8..12);
    assert_eq!(node.generator(1)[0], C64::new(4.0, 0.0));
    assert_eq!(node.gradient(0, 0)[0], C64::new(12.0, 0.0));
    assert_eq!(node.gradient(2, 2)[3], C64::new(47.0, 0.0));
    assert_eq!((node.lift().rows, node.lift().cols), (4, 2));
    assert_eq!(node.deviation(), Deviation::default());
    assert!(node.fast_noise().is_none());
    assert_eq!(node.decay(2).data.len(), 4);
}

/// `waves_of` gives each class's channels as a contiguous range of the class-sorted channels, empty for a class
/// without any.
#[test]
fn node_waves_of_classes() {
    let mut node = Node::empty([0.0; 3], [0.0; 3], 0.0, 1, vec![0.0], 1);
    let one = || mat(1, |_, _| C64::ZERO);
    node.channels = vec![channel(0, vec![(0, one())]), channel(2, vec![(0, one())]), channel(2, vec![(0, one())])];
    assert_eq!(node.waves_of(0), 0..1);
    assert_eq!(node.waves_of(1), 1..1);
    assert_eq!(node.waves_of(2), 1..3);
    assert_eq!(node.waves_of(3), 3..3);
}

/// Every node made counts once in `nodes_made`.
#[test]
fn node_nodes_made_counts() {
    let before = nodes_made();
    let _a = Node::empty([0.0; 3], [0.0; 3], 0.0, 1, vec![0.0], 1);
    let _b = Node::empty([0.0; 3], [0.0; 3], 0.0, 1, vec![0.0], 1);
    // Other tests may make nodes concurrently: at least these two.
    assert!(nodes_made() >= before + 2);
}

/// The decay is Σ L†L per slot, the cross products on the beat differences, and the generator's anti-Hermitian part
/// is −(i/2)Γ on every slot, also after the channels change and the decay is set again.
#[test]
#[ignore = "waits for motion-core::Mat::adjoint_mul, Mat::add_scaled, C64 arithmetic"]
fn node_decay_is_sum_of_channel_products() {
    let mut node = Node::empty([0.0; 3], [0.0; 3], 0.0, 2, vec![0.0, 2.0, -2.0], 2);
    let l0 = mat(2, |i, j| C64::new((i + 2 * j) as f64 * 0.3, 0.1 * i as f64));
    let l1 = mat(2, |i, j| C64::new(0.2 * (i as f64 - j as f64), 0.05));
    node.channels = vec![channel(0, vec![(0, l0.clone()), (1, l1.clone())])];
    // Beats: 0, +2, −2; Ω_k − Ω_k′.
    let beat = [0.0, 2.0, -2.0];
    let pair = |kp: usize, k: usize| beat.iter().position(|&b| b == beat[k] - beat[kp]);
    node.set_decay(&pair);
    let dot = |a: &Mat, b: &Mat, i: usize, j: usize| -> C64 {
        let mut s = C64::ZERO;
        for r in 0..2 {
            s = s.mul_add(a[(r, i)].conj(), b[(r, j)]);
        }
        s
    };
    for i in 0..2 {
        for j in 0..2 {
            let rest = dot(&l0, &l0, i, j) + dot(&l1, &l1, i, j);
            let up = dot(&l0, &l1, i, j); // k′ = 0, k = 1: Ω = +2, slot 1
            let down = dot(&l1, &l0, i, j); // slot 2
            for (slot, want) in [(0, rest), (1, up), (2, down)] {
                let got = node.decay(slot)[(i, j)];
                assert!((got - want).abs() <= 1e-14, "slot {slot} ({i},{j}): {got:?} vs {want:?}");
                let g = node.generator(slot)[i * 2 + j];
                let minus = want * C64::new(0.0, -0.5);
                assert!((g - minus).abs() <= 1e-14);
            }
        }
    }
    // The channels change: setting again replaces the decay, the generator carries the new one alone.
    node.channels = vec![channel(0, vec![(0, l1.clone())])];
    node.set_decay(&pair);
    for i in 0..2 {
        for j in 0..2 {
            let want = dot(&l1, &l1, i, j);
            assert!((node.decay(0)[(i, j)] - want).abs() <= 1e-14);
            assert!((node.generator(0)[i * 2 + j] - want * C64::new(0.0, -0.5)).abs() <= 1e-14);
            assert!(node.generator(1)[i * 2 + j].abs() <= 1e-15);
        }
    }
}

/// A class's wave number is the middle and its spread the half width of its elements' ω/c; ω ≤ 0 elements are not in
/// it; none without any ω > 0.
#[test]
fn node_class_of_frequencies() {
    let c = motion_core::units::SPEED_OF_LIGHT;
    let class = Class::of(&[2.0 * c, -1.0, 0.0, 4.0 * c], 0.5).unwrap();
    assert_eq!(class, Class { wave_number: 3.0, spread: 1.0, absorbed: 0.5 });
    assert!(Class::of(&[0.0, -3.0], 0.5).is_none());
}
