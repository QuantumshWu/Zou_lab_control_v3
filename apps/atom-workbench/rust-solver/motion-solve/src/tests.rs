use super::*;
use crate::testkit::{outcome, trajectory};
use motion_atom::testing;

#[test]
fn all_failed_before_the_first_output_is_refused_with_the_reasons() {
    let trap = motion_atom::Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0; 3] };
    let s = Schedule::new(&[0.0, 1.0], &trap, 1e-3, 0.0);
    let failed = |reason: &str| (trajectory(0, s.end), outcome(Fate::Failed { t: 0.5, reason: reason.into() }, vec![], 0.0, 0));
    let e = refuse_if_all_failed(&[failed("a"), failed("b"), failed("a")], &s).unwrap_err();
    assert!(e.contains("a；b"));
    let held = (trajectory(8, s.end), outcome(Fate::Held, vec![], 0.0, 0));
    assert!(refuse_if_all_failed(&[failed("a"), held.clone()], &s).is_ok());
    assert_eq!(failures(&[held.clone()]), None);
    assert!(failures(&[failed("a"), held]).unwrap().starts_with("1 条"));
}

#[test]
#[ignore = "waits for motion_atom::testing::scene"]
fn the_same_request_solves_bit_for_bit_the_same() {
    let r = testing::scene("two-level-rest");
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let x = solve(&r, &mut |m| a.push(format!("{m:?}"))).unwrap();
    let y = solve(&r, &mut |m| b.push(format!("{m:?}"))).unwrap();
    assert_eq!(x.populations, y.populations);
    assert_eq!(x.temperature_uk, y.temperature_uk);
    assert!(a.iter().any(|m| m.contains("Product")));
}

/// Moving points of a batch each solve bit for bit as alone, whatever ran beside them and in whatever order the pool
/// gave them its threads (`threads`): three short R1_TWEEZER runs, their shown numbers and every stage's counted work.
#[test]
fn moving_points_of_a_batch_are_each_their_own_solve() {
    let request = |duration: f64, temperature: f64| {
        let mut line: serde_json::Value = serde_json::from_str(include_str!("../refs/scenes/R1_TWEEZER.json")).unwrap();
        line["options"]["durationUs"] = duration.into();
        line["options"]["samples"] = 11.into();
        line["model"]["motion"]["temperatureUK"] = temperature.into();
        Request::from_native(&line).unwrap()
    };
    let requests = [request(20.0, 30.0), request(10.0, 60.0), request(20.0, 45.0)];
    let mut ended: Vec<Option<Solution>> = vec![None; requests.len()];
    solve_batch(&requests, &mut |point, event| {
        if let Event::Ended(result) = event {
            ended[point] = Some(result.unwrap());
        }
    });
    for (point, request) in requests.iter().enumerate() {
        let alone = solve(request, &mut |_| {}).unwrap();
        let batched = ended[point].as_ref().expect("every point ends");
        assert!(alone.trajectories > 0, "point {point} runs trajectories");
        assert_eq!(batched.trajectories, alone.trajectories, "point {point}");
        assert_eq!(batched.populations, alone.populations, "point {point}");
        assert_eq!(batched.estimated_errors, alone.estimated_errors, "point {point}");
        assert_eq!(batched.temperature_total_uk, alone.temperature_total_uk, "point {point}");
        assert_eq!(batched.loss_probability, alone.loss_probability, "point {point}");
        assert_eq!(batched.record.stage_work, alone.record.stage_work, "point {point}: the counted work");
    }
}
