use super::*;

/// Groups of a straight line s·t plus each group's own noise at every output (white, σ = 0.05), read as the
/// estimators read them: the mean and each group left out. Per output count, the series' (times, all and leaves).
fn line(outputs: usize, slope: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let groups = 20usize;
    let times: Vec<f64> = (0..outputs).map(|k| 1000.0 * k as f64 / (outputs - 1) as f64).collect();
    let mut state = 7u64;
    let mut normal = || {
        // Box–Muller on a fixed stream
        let mut u = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (u(), u());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    };
    // the noise drawn on the 1001-output grid's times, so a coarser grid reads the same values there
    let fine: Vec<Vec<f64>> = (0..groups).map(|_| (0..1001).map(|_| 0.05 * normal()).collect()).collect();
    let step = 1000 / (outputs - 1);
    let group = |g: usize, k: usize| slope * times[k] + fine[g][k * step];
    let all: Vec<f64> = (0..outputs).map(|k| (0..groups).map(|g| group(g, k)).sum::<f64>() / groups as f64).collect();
    let mut ys = vec![all];
    for left in 0..groups {
        ys.push((0..outputs).map(|k| (0..groups).filter(|&g| g != left).map(|g| group(g, k)).sum::<f64>() / (groups - 1) as f64).collect());
    }
    (times, ys)
}

/// The slope read on a noisy straight line: within three of its own errors of the truth everywhere, its error far
/// below the neighbours' difference's noise, and the same within their errors whether 101 outputs are read or 1001
/// (no output density in the reading, IMPL_kernel_tolerance §10).
#[test]
fn the_slope_is_the_line_s_whatever_the_outputs_density() {
    let s = 1e-4;
    let (t1, y1) = line(1001, s);
    let (t2, y2) = line(101, s);
    let (r1, r2) = (read(&t1, &y1), read(&t2, &y2));
    // the neighbours' difference's noise at 1001 outputs: √2·σ/√20 over 2 µs
    let difference = 2f64.sqrt() * 0.05 / 20f64.sqrt() / 2.0;
    for (k, &(v, e)) in r1.iter().enumerate() {
        assert!((v - s).abs() <= 3.0 * e + 1e-12, "1001 outputs, output {k}: {v:e} ± {e:e}");
        assert!(e < 0.2 * difference, "output {k}: error {e:e} against the difference's {difference:e}");
    }
    for (k, &(v, e)) in r2.iter().enumerate() {
        assert!((v - s).abs() <= 3.0 * e + 1e-12, "101 outputs, output {k}: {v:e} ± {e:e}");
        let (w, f) = r1[10 * k];
        assert!((v - w).abs() <= 3.0 * e.hypot(f), "output {k}: {v:e} ± {e:e} at 101 against {w:e} ± {f:e} at 1001");
    }
}
