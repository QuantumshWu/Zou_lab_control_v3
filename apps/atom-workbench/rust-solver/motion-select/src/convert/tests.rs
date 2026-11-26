use super::*;

#[test]
fn second_order_of_an_instantaneous_reading_is_its_clock_shift() {
    // R_c(t) = t on the outputs: at t = 10 with x̄_G = 0.25, R(10) − R(8) = 2; e_stat 0.1·10 = 1 is smaller.
    let series: Vec<(f64, f64)> = (0..=10).map(|k| (k as f64, k as f64)).collect();
    let (xd, e_path) = second_order(0.2, -3.0, &series, 10.0, false, 0.25, 0.1);
    assert!((xd - 0.6).abs() < 1e-15);
    assert!((e_path - 2.0).abs() < 1e-12, "{e_path}");
}

#[test]
fn second_order_of_an_integral_reading_reads_its_slope() {
    // A_c(t) = t² (ḡ = 2t): at t = 4 the slope on [3, 4] is 7, so x̄_G·|t·ḡ − A| = 0.1·|28 − 16| = 1.2;
    // e_stat 0.5·16 = 8 is larger and stands.
    let series: Vec<(f64, f64)> = (0..=5).map(|k| (k as f64, (k * k) as f64)).collect();
    let (_, e_path) = second_order(0.0, 0.0, &series, 4.0, true, 0.1, 0.0);
    assert!((e_path - 1.2).abs() < 1e-12, "{e_path}");
    let (_, e_path) = second_order(0.0, 0.0, &series, 4.0, true, 0.1, 0.5);
    assert!((e_path - 8.0).abs() < 1e-12, "{e_path}");
}

#[test]
fn the_courses_slope_is_the_central_difference_of_the_neighbours_read() {
    // V3's `Course::slope`: central where both neighbours are read, one-sided at an end and over a gap.
    let course = Course { times: vec![0.0, 1.0, 2.0, 4.0], temperature: vec![Some([1.0; 3]), Some([3.0; 3]), None, Some([11.0; 3])], halves: vec![[0.0; 3]; 4] };
    assert_eq!(course.slope(1, 0), (11.0 - 1.0) / 4.0, "over the unread output");
    assert_eq!(course.slope(0, 0), 2.0, "one-sided at the start");
    assert_eq!(course.slope(3, 2), (11.0 - 3.0) / 3.0, "one-sided at the end");
}

#[test]
fn the_courses_slope_spans_ts_window_where_it_has_one() {
    // V3's `temperature_slope`: T on a line 2 + 0.5t read at the outputs; a window of half width 1.5 at t = 3 reads
    // the line's slope through t = 1.5 and 4.5, whatever the noise at t = 3 itself.
    let times: Vec<f64> = (0..6).map(|k| k as f64).collect();
    let temperature = times.iter().map(|&t| Some([2.0 + 0.5 * t + if t == 3.0 { 7.0 } else { 0.0 }; 3])).collect();
    let mut halves = vec![[0.0; 3]; 6];
    halves[3] = [1.5; 3];
    let course = Course { times, temperature, halves };
    assert!((course.slope(3, 1) - 0.5).abs() < 1e-12, "{}", course.slope(3, 1));
}

