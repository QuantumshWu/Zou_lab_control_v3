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

/// A step's round is its trajectories so far, kept across its rungs and started again at a new step; the product's
/// starts at the pilot's level and carries the stop's number, which no other step reads.
#[test]
fn a_round_counts_the_steps_trajectories_so_far() {
    let (tx, _rx) = channel();
    let mut out = Outbox::new(0, tx, Default::default());
    let pace = out.pace().clone();
    out.stage(Stage::Scout { rung: 0, tau: 1.0 });
    assert_eq!(pace.round(), None, "nothing run yet");
    (0..5).for_each(|_| pace.ran());
    out.read(Some(2.0));
    assert_eq!(pace.round(), Some(Round { ran: 5, over_target: None }), "the scout reads no stop's number");
    out.stage(Stage::Scout { rung: 1, tau: 0.5 });
    (0..3).for_each(|_| pace.ran());
    assert_eq!(pace.round(), Some(Round { ran: 8, over_target: None }), "a new rung of the same step");
    out.stage(Stage::Pilot { rung: 1, tau: 0.5 });
    assert_eq!(pace.round(), None, "a new step");
    out.stage(Stage::Product { rung: 1, tau: 0.5 });
    pace.start_at(320);
    out.read(Some(1.8));
    (0..2).for_each(|_| pace.ran());
    assert_eq!(pace.round(), Some(Round { ran: 322, over_target: Some(1.8) }));
    out.read(None);
    assert_eq!(pace.round(), Some(Round { ran: 322, over_target: None }), "no number: none");
}

/// A round goes out where it changed since the last one sent, a `ROUND` after it at least, and only under a stage; one
/// that has not changed (a stuck worker's) never does.
#[test]
fn a_round_goes_out_when_it_changed_at_most_once_a_second() {
    let mut clock = Clock::new(0);
    let (start, round) = (clock.last, |ran| Some(Round { ran, over_target: None }));
    assert_eq!(clock.round_due(round(8), start), None, "no stage yet");
    clock.sent(&Message::Stage(Stage::Scout { rung: 0, tau: 1.0 }));
    assert_eq!(clock.round_due(None, start), None, "nothing counted yet");
    let first = clock.round_due(round(8), start).expect("the first round");
    clock.sent(&Message::Round(first.0, first.1));
    let at = clock.last;
    assert_eq!(clock.round_due(round(16), at + ROUND / 2), None, "changed, but within a second of the last");
    let next = Some((Stage::Scout { rung: 0, tau: 1.0 }, Round { ran: 16, over_target: None }));
    assert_eq!(clock.round_due(round(16), at + ROUND), next);
    assert_eq!(clock.round_due(round(8), at + ROUND * 30), None, "unchanged: never, however long");
    let product = Stage::Product { rung: 0, tau: 1.0 };
    clock.sent(&Message::Stage(product));
    let over = Some(Round { ran: 8, over_target: Some(1.5) });
    assert_eq!(clock.round_due(over, at + ROUND * 2), Some((product, over.unwrap())), "the stop's number alone changed");
}
