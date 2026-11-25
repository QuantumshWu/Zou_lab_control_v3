use super::*;

fn readings(n: usize, f: impl Fn(f64) -> f64, se: f64) -> Vec<AnalysisReading> {
    (0..n)
        .map(|k| {
            let t = k as f64;
            AnalysisReading { t, values: vec![Estimate { value: f(t), se: Some(se), groups: 8 }] }
        })
        .collect()
}

/// A reading on a line within its noise stands whole: the two ends alone, however many candidates.
#[test]
#[ignore = "waits for motion-core::gamma_upper"]
fn a_line_stands_whole() {
    let times = analysis_times(&readings(257, |t| 1.0 + 0.01 * t, 0.1), f64::INFINITY);
    assert_eq!(times, vec![0.0, 256.0]);
}

/// A step far beyond the noise is followed down to the candidates around it; the times ascend, both ends in.
#[test]
#[ignore = "waits for motion-core::gamma_upper"]
fn a_step_is_followed_to_the_candidates() {
    let times = analysis_times(&readings(257, |t| if t < 100.5 { 0.0 } else { 1.0 }, 0.01), f64::INFINITY);
    assert_eq!((times[0], *times.last().unwrap()), (0.0, 256.0));
    assert!(times.windows(2).all(|w| w[0] < w[1]));
    assert!(times.contains(&100.0) && times.contains(&101.0), "{times:?}");
}

/// A reading with no SE splits nothing; one reading is its own end; the result is a pure function of its inputs.
#[test]
#[ignore = "waits for motion-core::gamma_upper"]
fn unknown_noise_splits_nothing() {
    let mut r = readings(65, |t| (t * 0.3).sin(), 0.0);
    for x in &mut r {
        x.values[0].se = None;
    }
    assert_eq!(analysis_times(&r, f64::INFINITY), vec![0.0, 64.0]);
    assert_eq!(analysis_times(&r[..1], 1.0), vec![0.0]);
    let s = readings(65, |t| (t * 0.3).sin(), 1e-3);
    assert_eq!(analysis_times(&s, 8.0), analysis_times(&s, 8.0));
}

/// A narrow peak between the middle and the quarters of a long interval is seen through the reads a quarter of the
/// window apart, missed with an unbounded window.
#[test]
#[ignore = "waits for motion-core::gamma_upper"]
fn the_window_bounds_the_reads_spacing() {
    let peak = |t: f64| if (t - 40.0).abs() < 0.5 { 1.0 } else { 0.0 };
    assert_eq!(analysis_times(&readings(257, peak, 0.01), f64::INFINITY), vec![0.0, 256.0]);
    let times = analysis_times(&readings(257, peak, 0.01), 32.0);
    assert!(times.len() > 2, "{times:?}");
}
