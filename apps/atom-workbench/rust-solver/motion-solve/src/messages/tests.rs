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
    let mut out = Outbox::new(3, tx, Default::default());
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

/// A round is the trajectories run of those asked for; a new one starts where none was left to run, and at a new
/// stage.
#[test]
fn a_round_counts_the_trajectories_run_of_those_asked_for() {
    let (tx, _rx) = channel();
    let mut out = Outbox::new(0, tx, Default::default());
    let pace = out.pace().clone();
    assert_eq!(pace.round(), None, "nothing asked for");
    pace.ask(16);
    (0..5).for_each(|_| pace.ran());
    assert_eq!(pace.round(), Some(Round { done: 5, asked: 16 }));
    pace.ask(8);
    assert_eq!(pace.round(), Some(Round { done: 5, asked: 24 }), "more of the same round");
    (0..19).for_each(|_| pace.ran());
    pace.ask(4);
    assert_eq!(pace.round(), Some(Round { done: 0, asked: 4 }), "none was left: a new round");
    out.stage(Stage::Pilot { rung: 0, tau: 1.0 });
    assert_eq!(pace.round(), None, "a new stage has asked for nothing yet");
}
