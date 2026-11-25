use super::*;
use std::sync::mpsc::channel;

#[test]
fn clock_due_after_checkpoint() {
    let clock = Clock::new(0);
    assert!(!clock.due_at(clock.last));
    assert!(clock.due_at(clock.last + CHECKPOINT));
}

#[test]
fn resend_only_when_nodes_grew_in_stage_without_trajectories() {
    let mut clock = Clock::new(5);
    assert_eq!(clock.resend(9), None, "no stage yet");
    clock.sent(&Message::Stage(Stage::Select));
    assert_eq!(clock.resend(5), None, "the node count did not grow");
    assert_eq!(clock.resend(6), Some(Stage::Select));
    assert_eq!(clock.resend(6), None, "not again without growth");
    clock.sent(&Message::Stage(Stage::Pilot { rung: 0, tau: 1.0 }));
    assert_eq!(clock.resend(100), None, "trajectory stages send their own checkpoints");
}

#[test]
fn outbox_sends_a_stage_only_when_it_changed() {
    let (tx, rx) = channel();
    let mut out = Outbox::new(tx);
    out.stage(Stage::Model);
    out.stage(Stage::Model);
    out.stage(Stage::Scout { rung: 0, tau: 1.0 });
    out.stage(Stage::Scout { rung: 1, tau: 0.5 });
    out.restage(Stage::Scout { rung: 1, tau: 0.5 });
    drop(out);
    let stages: Vec<Stage> = rx.iter().map(|m| match m {
        Message::Stage(s) => s,
        _ => unreachable!(),
    }).collect();
    assert_eq!(stages, vec![Stage::Model, Stage::Scout { rung: 0, tau: 1.0 }, Stage::Scout { rung: 1, tau: 0.5 }, Stage::Scout { rung: 1, tau: 0.5 }]);
}
