use super::*;
use crate::result::{histograms, Assembly, Solution, Totals};
use motion_stats::{Ledger, Total};

fn solution(trajectories: u64) -> Solution {
    let t = Total { error: 0.0, target: 1.0 };
    let d = histograms(&[vec![0.0]], &[0]);
    Solution {
        populations: vec![],
        estimated_errors: vec![],
        temperature_uk: vec![],
        temperature_errors_uk: vec![],
        temperature_total_uk: vec![],
        temperature_total_errors_uk: vec![],
        mean_velocity_mps: vec![],
        mean_velocity_errors_mps: vec![],
        mean_velocity_targets_mps: vec![],
        push: vec![],
        push_errors: vec![],
        push_targets: vec![],
        mean_occupation: vec![],
        trap_frequency_khz: [1.0; 3],
        loss_probability: vec![],
        velocity: [d.clone(), d.clone(), d.clone()],
        position: [d.clone(), d.clone(), d],
        classical: vec![],
        trajectories,
        time_step_us: 1.0,
        method: String::new(),
        beyond: vec![],
        approximations: Ledger::new(vec![]),
        totals: Totals { population: Some(t), temperature: Some(t), velocity: Some(t), push: Some(t) },
        notes: vec![],
        record: Assembly::default().record,
    }
}

#[test]
fn progress_sends_a_result_on_two_groups_and_never_fewer_trajectories() {
    let mut p = Progress::default();
    assert!(p.next(solution(8), 1).is_none(), "one group: nothing to send yet");
    assert_eq!(p.next(solution(16), 2).unwrap().trajectories, 16);
    assert_eq!(p.next(solution(8), 3).unwrap().trajectories, 16, "fewer trajectories: the last again");
    assert_eq!(p.next(solution(24), 1).unwrap().trajectories, 16, "one group: the last again");
    assert_eq!(p.next(solution(24), 3).unwrap().trajectories, 24);
}
