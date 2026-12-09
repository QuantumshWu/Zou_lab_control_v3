use super::*;
use std::sync::mpsc::channel;

#[test]
fn clock_due_after_the_liveness_interval() {
    let clock = Clock::new(0);
    assert!(!clock.due_at(clock.last));
    assert!(clock.due_at(clock.last + ALIVE));
    assert!(ALIVE * 8 <= CHECKPOINT * 2, "far below the app's wait");
}

#[test]
fn resend_only_when_work_was_done_whatever_the_stage() {
    let mut clock = Clock::new(5);
    assert_eq!(clock.resend(9), None, "no stage yet");
    clock.sent(&Message::Stage(Stage::Model));
    assert_eq!(clock.resend(5), None, "no work was done");
    assert_eq!(clock.resend(6), Some(Stage::Model));
    assert_eq!(clock.resend(6), None, "not again without growth");
    clock.sent(&Message::Stage(Stage::Pilot { rung: 0, tau: 1.0 }));
    // A stage that runs trajectories is no exception: a block of them may outlast the app's wait.
    assert_eq!(clock.resend(6), None, "no work was done since");
    assert_eq!(clock.resend(100), Some(Stage::Pilot { rung: 0, tau: 1.0 }));
}

#[test]
fn outbox_sends_a_stage_only_when_it_changed() {
    let (tx, rx) = channel();
    let mut out = Outbox::new(3, tx);
    out.stage(Stage::Model);
    out.stage(Stage::Model);
    out.stage(Stage::Scout { rung: 0, tau: 1.0 });
    out.stage(Stage::Scout { rung: 1, tau: 0.5 });
    drop(out);
    let stages: Vec<Stage> = rx.iter().map(|m| match m {
        (3, Event::Message(Message::Stage(s))) => s,
        _ => unreachable!("a stage of point 3"),
    }).collect();
    assert_eq!(stages, vec![Stage::Model, Stage::Scout { rung: 0, tau: 1.0 }, Stage::Scout { rung: 1, tau: 0.5 }]);
}
