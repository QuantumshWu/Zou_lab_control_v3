use super::*;

/// A law 𝓛(u) = −γ(u + ½) − ε sin(3u) and a norm that differs from it by `offset`.
fn pair(gamma: f64, eps: f64, offset: f64) -> (impl FnMut(f64) -> (f64, f64, Work), impl FnMut(f64) -> (f64, Work)) {
    (
        move |u: f64| (-gamma * (u + 0.5) - eps * (3.0 * u).sin(), gamma + 3.0 * eps * (3.0 * u).cos(), Work(1.0)),
        move |u: f64| (-gamma * (u + 0.5) + offset, Work(1.0)),
    )
}

#[test]
fn the_root_of_the_law_is_found_to_round_off() {
    let (mut law, mut norm) = pair(2.0, 0.05, 0.01);
    let threshold = -1.2_f64;
    let (found, _) = find(-0.5, 0.5, threshold, &mut law, &mut norm);
    let u = found.expect("a root").u;
    assert!((law(u).0 - threshold).abs() <= 1e-14, "{}", law(u).0 - threshold);
}

#[test]
fn the_three_edges() {
    // No root anywhere.
    let (mut law, mut norm) = pair(0.1, 0.0, 0.0);
    assert_eq!(find(-0.5, 0.5, -5.0, &mut law, &mut norm).0, None);
    // Edge 1: the norm stays above the threshold, the law crosses before the end.
    let (mut law, mut norm) = pair(2.0, 0.0, 0.5);
    let u = find(-0.5, 0.5, -1.8, &mut law, &mut norm).0.expect("edge 1").u;
    assert!((u - 0.4).abs() < 1e-14);
    // Edge 3: the norm crosses, the law does not reach the threshold by the end.
    let (mut law, mut norm) = pair(2.0, 0.0, -0.5);
    assert_eq!(find(-0.5, 0.5, -2.2, &mut law, &mut norm).0, None);
}
