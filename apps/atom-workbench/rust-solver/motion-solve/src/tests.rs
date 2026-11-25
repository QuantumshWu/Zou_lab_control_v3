use super::*;
use crate::testkit::{outcome, trajectory};
use motion_atom::testing;
use std::time::Instant;

#[test]
fn all_failed_before_the_first_output_is_refused_with_the_reasons() {
    let trap = motion_atom::Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0; 3] };
    let s = Schedule::new(&[0.0, 1.0], &trap, 1e-3);
    let failed = |reason: &str| (trajectory(0, s.end), outcome(Fate::Failed { t: 0.5, reason: reason.into() }, vec![], 0.0, 0, 0.0));
    let e = refuse_if_all_failed(&[failed("a"), failed("b"), failed("a")], &s).unwrap_err();
    assert!(e.contains("a；b"));
    let held = (trajectory(8, s.end), outcome(Fate::Held, vec![], 0.0, 0, 0.0));
    assert!(refuse_if_all_failed(&[failed("a"), held.clone()], &s).is_ok());
    assert_eq!(failures(&[held.clone()]), None);
    assert!(failures(&[failed("a"), held]).unwrap().starts_with("1 条"));
}

#[test]
#[ignore = "waits for motion_atom::testing::scene"]
fn the_cache_key_drops_the_times() {
    let a = testing::scene("two-level-rest");
    let mut b = a.clone();
    b.times_us = vec![0.0, 7.0];
    assert_eq!(key(&a), key(&b));
}

#[test]
#[ignore = "waits for motion_atom, motion_model, motion_step and motion_select"]
fn the_same_request_solves_bit_for_bit_the_same() {
    let r = testing::scene("two-level-rest");
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let x = solve(&r, &mut |m| a.push(format!("{m:?}"))).unwrap();
    let y = solve(&r, &mut |m| b.push(format!("{m:?}"))).unwrap();
    assert_eq!(x.populations, y.populations);
    assert_eq!(x.temperature_uk, y.temperature_uk);
    assert!(a.iter().any(|m| m.contains("Product")));
}

/// The end-to-end report of one scene (a measurement, ignored): `ZLC_REQUEST` a contract request's JSON file, read by
/// `Request::from_native` (the app's own configurations, e.g. motion/refs/requests/PGC3D_1ms.json), else `ZLC_SCENE`
/// the testing scene; `ZLC_US` the run's length (µs), `ZLC_SAMPLES` the outputs, each overriding the request's. Prints the messages with their times, P, τ, the trajectories, the last
/// output's readings with their accounts (A, c, S, E, target), the beyond outputs, the stages' times and work.
#[test]
#[ignore = "an end-to-end measurement, run by name"]
fn report() {
    let (scene, mut r) = match std::env::var("ZLC_REQUEST") {
        Ok(path) => {
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let line: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
            (path, Request::from_native(&line).unwrap_or_else(|e| panic!("refused: {e}")))
        }
        Err(_) => {
            let scene = std::env::var("ZLC_SCENE").unwrap_or_else(|_| "two-level-rest".into());
            let request = testing::scene(&scene);
            (scene, request)
        }
    };
    let length: f64 = std::env::var("ZLC_US").ok().and_then(|x| x.parse().ok()).unwrap_or(*r.times_us.last().unwrap());
    let samples: usize = std::env::var("ZLC_SAMPLES").ok().and_then(|x| x.parse().ok()).unwrap_or(r.times_us.len());
    r.times_us = (0..samples).map(|i| length * i as f64 / (samples - 1) as f64).collect();
    let start = Instant::now();
    let mut log = Vec::new();
    let result = solve(&r, &mut |m| {
        let what = match &m {
            Message::Stage(s) => format!("{s:?}"),
            Message::Checkpoint(s, left) => format!("Checkpoint({} trajectories, left {left:?} ms)", s.trajectories),
        };
        let line = format!("{:9.1} ms  {what}", start.elapsed().as_secs_f64() * 1e3);
        eprintln!("  {line}");
        log.push(line);
    });
    println!("== {scene}: {length} µs, {samples} outputs, {:.1} s", start.elapsed().as_secs_f64());
    for line in &log {
        println!("  {line}");
    }
    let s = match result {
        Ok(s) => s,
        Err(e) => {
            println!("  Err: {e}");
            return;
        }
    };
    let k = s.populations.len() - 1;
    println!("  P: {} states {:?}; τ = {} µs; trajectories {}", s.record.slow_set.len(), s.record.slow_set, s.time_step_us, s.trajectories);
    println!("  method: {}", s.method);
    println!("  last: loss {:.5}, T {:?} total {:.4} µK, push {:?}, v {:?}", s.loss_probability[k], s.temperature_uk[k], s.temperature_total_uk[k], s.push[k], s.mean_velocity_mps[k]);
    let top: Vec<String> = s.populations[k].iter().enumerate().filter(|(_, p)| **p > 1e-3).map(|(i, p)| format!("{i}:{p:.4}")).collect();
    println!("  rows: {}", top.join(" "));
    for look in s.approximations.looks().iter().filter(|l| l.output == k) {
        if matches!(look.quantity, motion_stats::Quantity::Row(i) if s.populations[k][i] < 1e-3) {
            continue;
        }
        let a = look.account;
        println!("  {:?}: A {:.3e} c {:.3e} S {:.3e} E {:.3e} / target {:.3e}", look.quantity, a.model, a.step, a.statistics, a.total(), a.target);
    }
    for out in 1..=k {
        let worst = s.approximations.looks().iter().filter(|l| l.output == out).max_by(|a, b| (a.account.total() / a.account.target).total_cmp(&(b.account.total() / b.account.target)));
        if let Some(l) = worst {
            println!("  output {out} worst: {:?} E/target {:.3}", l.quantity, l.account.total() / l.account.target);
        }
    }
    println!("  beyond {:?}; reason {:?}; flagged {:?}", s.beyond, s.reason, s.approximations.flagged);
    println!("  times (ms) {:?}", s.record.stage_times_ms);
    println!("  work {:?}", s.record.stage_work);
    for n in &s.notes {
        println!("  note: {n}");
    }
}
