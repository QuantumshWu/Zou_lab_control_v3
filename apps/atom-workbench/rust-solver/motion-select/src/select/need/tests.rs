use super::*;
use motion_core::Work;
use motion_stats::{Read, Start};
use motion_step::Reading;

/// Eight held runs in four groups, row 0 spread by the group and the member, one reading at t = 1.
fn runs() -> Vec<(Trajectory, Outcome)> {
    (0..4u64)
        .flat_map(|g| (0..2u64).map(move |m| (g, m)))
        .map(|(g, m)| {
            let start = Start { trajectory: g * GROUP as u64 + m, state: 0, r: [0.0; 3], kappa: [0.0; 3] };
            let mut rows = vec![0.0; 32];
            rows[0] = 0.3 + 0.1 * g as f64 + 0.05 * m as f64;
            rows[1] = 1.0 - rows[0];
            let reading = Reading { t: 1.0, held: true, rows, r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] };
            let o = Outcome {
                readings: vec![reading],
                deviation: (0.0, 0.0),
                work: Work(1.0),
                fate: Fate::Held,
                checkpoints: Vec::new(),
                steps: 1,
                jumps: 0,
                photon_k2: 0.0,
                fast_account: (0.0, 0.0),
                least_intensity: 1.0,
                walked_k2: [0.0; 3],
                walked_nodes: 0,
            };
            (Trajectory { start, seed: 0, lattice: 1.0, end: 1.0, spacing: 1.0 }, o)
        })
        .collect()
}

fn look(x: f64) -> Look {
    Look { quantity: Quantity::Row(0), output: 0, read: Read { x, se: 0.0, nu: 3.0 }, target: 0.05, nodes: 0.0, asymptotic: true }
}

#[test]
fn the_need_is_in_real_trajectories_from_the_scouts_spread() {
    let s = Spreads::of(&runs(), &[1.0], 1.0);
    let n0 = s.need(&[look(0.0)], &|_| 0.0);
    // σ per trajectory about 0.1: N = (2σ/0.05)² of order 10², not the relative z² = 4.
    assert!(n0 > 4.0 && n0.is_finite(), "{n0}");
    // A model error leaves less room: more trajectories; none at all where it fills the target.
    assert!(s.need(&[look(0.03)], &|l| l.read.most(CONFIDENCE)) > n0);
    assert!(s.need(&[look(0.06)], &|l| l.read.most(CONFIDENCE)).is_infinite());
}
