//! A board with a live source and a consumer of it, through the consumer's own deliveries:
//! its group waits for it only for the shot it owes.
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use zlc_core::dataset::{DataBlock, Validity};
use zlc_core::runtime::{Bundle, Declaration, Delivery, DeliveryPolicy, Follower, Front, Generation, GenerationId, Input, Publication, Read, ReadMode, Runtime, RuntimeError, Start, Storage, Subscription};
use zlc_core::schema::{Axis, Coordinates, DatasetSchema, Domain, ValidityContract, ValueSchema};
use zlc_core::{DType, OwnedBuffer};

fn schema() -> Arc<DatasetSchema> {
    let one = |id: &str, role: &str| Domain::dense(vec![1], vec![Axis::new(id.into(), id.into(), role.into(), Coordinates::Index { origin: 0, len: 1 }, None, None, None, None).unwrap()]).unwrap();
    DatasetSchema::new(one("r", "repeat"), one("p", "point"), one("c", "scalar"), ValueSchema::new(DType::F64, None, None, ValidityContract::Value).unwrap()).unwrap()
}

fn declare(signal: &str, schema: &Arc<DatasetSchema>) -> Vec<Declaration> { vec![Declaration { signal: signal.into(), schema: schema.clone(), storage: Storage::Latest }] }

/// The next run a follower has, now.
fn next_run(follower: &Follower) -> Subscription { follower.next(Duration::ZERO).unwrap().expect("a run") }

struct Rig { plane: Runtime, schema: Arc<DatasetSchema>, source: Generation, derived: Generation, follower: Option<Follower>, feed: Option<Subscription>, front: Front, answers: u64,
    /// The source's runs, in the order they began.
    runs: Vec<GenerationId> }

impl Rig {
    fn new(policy: DeliveryPolicy) -> Self {
        let (plane, schema) = (Runtime::new(), schema());
        let follower = plane.follow("scan", false, ReadMode::Event, policy, Start::Next).unwrap();
        let source = plane.begin("scan", declare("scan", &schema), json!({})).unwrap();
        let feed = next_run(&follower);
        let derived = plane.begin_consuming("fit", declare("fit", &schema), json!({}), "scan".into(), Some(source.id()), Some(follower.ticket())).unwrap();
        Self { plane, schema, runs: vec![source.id()], source, derived, follower: Some(follower), feed: Some(feed), front: Front::default(), answers: 0 }
    }

    /// The source ends its run and begins another.
    fn restart(&mut self) {
        self.plane.seal(&self.source, json!({})).unwrap();
        self.source = self.plane.begin("scan", declare("scan", &self.schema), json!({})).unwrap();
        self.runs.push(self.source.id());
    }

    /// The consumer has gone through the run it is of, and ends with it.
    fn end(&mut self) {
        assert!(matches!(self.feed.take().unwrap().next(Duration::ZERO), Err(RuntimeError::Sealed)));
        self.plane.seal(&self.derived, json!({})).unwrap();
    }

    /// It goes into its source's next run.
    fn go_on(&mut self) {
        let follower = self.follower.as_ref().unwrap();
        let feed = next_run(follower);
        self.derived = self.plane.begin_consuming("fit", declare("fit", &self.schema), json!({}), "scan".into(), Some(feed.generation()), Some(follower.ticket())).unwrap();
        self.feed = Some(feed);
    }

    fn block(&self) -> Arc<DataBlock> { DataBlock::new(self.schema.clone(), OwnedBuffer::from_vec(vec![0.0]).into(), Validity::Uniform(true), None).unwrap() }

    fn publish(&self, ordinal: u64) {
        self.plane.commit(&self.source, &Bundle { inputs: vec![Input::Event { signal: "scan".into(), ordinal, data: self.block(), origin: None, shot_time: None }], metadata: json!({}), parents: vec![] }).unwrap();
    }

    /// The consumer takes its next delivery, which also says it finished the last.
    fn take(&self) -> Arc<Delivery> { self.feed.as_ref().unwrap().next(Duration::ZERO).unwrap().expect("a delivery") }

    /// It finished the last with nothing to take next.
    fn finish(&self) { assert!(self.feed.as_ref().unwrap().next(Duration::ZERO).unwrap().is_none()); }

    fn answer(&mut self, delivery: &Delivery) {
        let parent: Arc<Publication> = delivery.publications[0].clone();
        let ordinal = self.answers;
        self.answers += 1;
        let data = self.block();
        self.plane.commit(&self.derived, &Bundle { inputs: vec![Input::Event { signal: "fit".into(), ordinal, data, origin: None, shot_time: None }], metadata: json!({}), parents: vec![parent] }).unwrap();
    }

    /// What the board shows of the source and of the consumer (None: it has nothing of it).
    fn reads(&mut self) -> [Option<Read>; 2] {
        let requests = [(self.source.clone(), Arc::<str>::from("scan"), None), (self.derived.clone(), Arc::<str>::from("fit"), None)];
        let mut reads = self.plane.read_coherent_views(&requests, &mut self.front).into_iter()
            .map(|read| match read { Ok(read) => Some(read), Err(RuntimeError::NoData) => None, Err(error) => panic!("{error:?}") });
        [(); 2].map(|_| reads.next().unwrap())
    }

    /// (the source's shown ordinal, the consumer's shown ordinal).
    fn board(&mut self) -> (Option<u64>, Option<u64>) {
        let [source, derived] = self.reads().map(|read| read.and_then(|read| read.key().ordinal));
        (source, derived)
    }

    /// The source's shot each is of: which of its runs, and which event of that.
    fn shots(&mut self) -> [Option<(usize, u64)>; 2] {
        let reads = self.reads();
        reads.map(|read| read.map(|read| {
            let (run, revision) = read.shot_roots().into_iter().next().unwrap();
            (self.runs.iter().position(|id| *id == run).unwrap(), revision - 1)
        }))
    }
}

const FOLLOW: DeliveryPolicy = DeliveryPolicy::Follow;

/// Answers once every ten events: the source stays live, and the answer and its shot show together.
#[test]
fn a_consumer_with_no_answer_owes_nothing_and_an_answer_is_shown_with_its_shot() {
    let mut rig = Rig::new(FOLLOW);
    for ordinal in 0..35u64 {
        rig.publish(ordinal);
        let delivery = rig.take();
        if ordinal % 10 == 9 {
            // It has the newest in hand: the source waits, nothing goes back or blanks.
            let before = rig.board();
            assert_eq!(before.0, Some(ordinal - 1), "the source waits for the answer of its newest");
            rig.answer(&delivery);
            assert_eq!(rig.board(), (Some(ordinal), Some(ordinal / 10)), "together");
        }
        rig.finish();
        assert_eq!(rig.board().0, Some(ordinal), "nothing owed: the source is live");
    }
    assert_eq!(rig.board(), (Some(34), Some(2)), "and the answer stands");
}

/// An answer of every event: same-shot as ever while it keeps up.
#[test]
fn a_consumer_that_keeps_up_is_shown_with_its_shot() {
    let mut rig = Rig::new(FOLLOW);
    for ordinal in 0..6u64 {
        rig.publish(ordinal);
        let delivery = rig.take();
        if ordinal > 0 { assert_eq!(rig.board(), (Some(ordinal - 1), Some(ordinal - 1)), "the pair waits for the answer"); }
        rig.answer(&delivery);
        assert_eq!(rig.board(), (Some(ordinal), Some(ordinal)));
    }
}

/// Behind by more than the newest: the source does not wait, and the consumer shows
/// what it has answered; once caught up the pair are one shot again.
#[test]
fn a_consumer_catching_up_holds_nothing_back() {
    let mut rig = Rig::new(FOLLOW);
    for ordinal in 0..12u64 { rig.publish(ordinal); }
    assert_eq!(rig.board(), (Some(11), None), "it is far behind, with nothing to show yet");
    let mut last = None;
    for caught in 0..10u64 {
        let delivery = rig.take();
        rig.answer(&delivery);
        last = Some(caught);
        assert_eq!(rig.board(), (Some(11), last), "the source stays on its newest");
    }
    // Only the newest is left.
    let delivery = rig.take();
    rig.answer(&delivery);
    let delivery = rig.take();
    assert_eq!(rig.board().0, Some(11), "a source shown never goes back");
    rig.answer(&delivery);
    rig.finish();
    assert_eq!(rig.board(), (Some(11), Some(11)));
    rig.publish(12);
    let delivery = rig.take();
    assert_eq!(rig.board(), (Some(11), Some(11)), "keeping up again: it waits");
    rig.answer(&delivery);
    assert_eq!(rig.board(), (Some(12), Some(12)));
    assert_eq!(last, Some(9));
}

/// The pair goes from one run of the source to the next together, as long as the consumer is to go into that; for one
/// that no longer follows its source nothing waits.
#[test]
fn a_pair_goes_to_the_next_run_together_and_waits_for_nobody_that_is_gone() {
    let mut rig = Rig::new(FOLLOW);
    rig.publish(0);
    let shot = rig.take();
    rig.answer(&shot);
    let pair = [Some((0, 0)); 2];
    assert_eq!(rig.shots(), pair);
    rig.restart();
    rig.publish(0);
    assert_eq!(rig.shots(), pair, "the next run has a shot, the consumer is still in the one before");
    rig.end();
    assert_eq!(rig.shots(), pair, "between its runs");
    rig.go_on();
    assert_eq!(rig.shots(), pair, "in the next, with nothing of it yet");
    let shot = rig.take();
    rig.answer(&shot);
    assert_eq!(rig.shots(), [Some((1, 0)); 2], "together");
    // Told to stop once it was through: what it made stands, and the source's next run is shown as it comes.
    rig.restart();
    rig.end();
    rig.publish(0);
    assert_eq!(rig.shots(), [Some((1, 0)); 2]);
    rig.follower = None;
    assert_eq!(rig.shots(), [Some((2, 0)), Some((1, 0))]);
    rig.publish(1);
    assert_eq!(rig.shots(), [Some((2, 1)), Some((1, 0))]);
}

/// A run the consumer failed on is shown without it, and when the next one begins the pictures wait where they are: its
/// last answer, of a run before, brings none of that back.
#[test]
fn a_run_its_consumer_failed_on_is_shown_and_nothing_before_it_again() {
    let mut rig = Rig::new(FOLLOW);
    rig.publish(0);
    let shot = rig.take();
    rig.answer(&shot);
    rig.restart();
    rig.end();
    rig.publish(0);
    drop(next_run(rig.follower.as_ref().unwrap()));
    assert_eq!(rig.shots(), [Some((1, 0)), Some((0, 0))]);
    rig.publish(1);
    assert_eq!(rig.shots(), [Some((1, 1)), Some((0, 0))]);
    rig.restart();
    rig.publish(0);
    assert_eq!(rig.shots(), [Some((1, 1)), Some((0, 0))], "it is to answer this one");
    rig.go_on();
    let shot = rig.take();
    rig.answer(&shot);
    assert_eq!(rig.shots(), [Some((2, 0)); 2]);
}

/// Nor does a consumer that is still making its way through the run before.
#[test]
fn a_consumer_slow_to_finish_a_run_brings_no_picture_of_it_back() {
    let mut rig = Rig::new(FOLLOW);
    for ordinal in 0..3 { rig.publish(ordinal); }
    rig.restart();
    rig.publish(0);
    assert_eq!(rig.shots(), [Some((1, 0)), None], "far behind, it holds nothing back");
    for _ in 0..3 {
        let shot = rig.take();
        rig.answer(&shot);
        assert_eq!(rig.shots()[0], Some((1, 0)));
    }
    rig.end();
    assert_eq!(rig.shots()[0], Some((1, 0)));
    rig.go_on();
    let shot = rig.take();
    rig.answer(&shot);
    assert_eq!(rig.shots(), [Some((1, 0)); 2]);
}

/// A chain (frames -> occupancy -> survival): a consumer that has answered the newest and
/// waits for more is caught up, not gone, and so is one that has ended with its source. While
/// its own consumer still owes that shot, the source waits with them: the picture and its
/// judgement are never split by the slower stage (the lab's occupied overlay blinked off for
/// a moment on every shot).
#[test]
fn a_caught_up_consumer_keeps_its_source_with_its_own_consumers_shot() {
    let (plane, schema) = (Runtime::new(), schema());
    let block = DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![0.0]).into(), Validity::Uniform(true), None).unwrap();
    let commit = |run: &Generation, signal: &str, ordinal: u64, parents: Vec<Arc<Publication>>|
        plane.commit(run, &Bundle { inputs: vec![Input::Event { signal: signal.into(), ordinal, data: block.clone(), origin: None, shot_time: None }], metadata: json!({}), parents }).unwrap();
    let [first_source, second_source] = ["frames", "occupied"].map(|signal| plane.follow(signal, false, ReadMode::Event, FOLLOW, Start::Next).unwrap());
    let source = plane.begin("frames", declare("frames", &schema), json!({})).unwrap();
    let first_feed = next_run(&first_source);
    let first = plane.begin_consuming("occupancy", declare("occupied", &schema), json!({}), "frames".into(), Some(source.id()), Some(first_source.ticket())).unwrap();
    let second_feed = next_run(&second_source);
    let second = plane.begin_consuming("survival", declare("survival", &schema), json!({}), "occupied".into(), Some(first.id()), Some(second_source.ticket())).unwrap();
    let mut front = Front::default();
    let mut board = || {
        let requests = [(source.clone(), Arc::<str>::from("frames"), None), (first.clone(), Arc::<str>::from("occupied"), None),
                        (second.clone(), Arc::<str>::from("survival"), None)];
        plane.read_coherent_views(&requests, &mut front).iter().map(|read| read.as_ref().ok().and_then(|read| read.key().ordinal)).collect::<Vec<_>>()
    };
    let take = |feed: &Subscription| feed.next(Duration::ZERO).unwrap().expect("a delivery");
    for ordinal in 0..4u64 {
        commit(&source, "frames", ordinal, vec![]);
        let delivery = take(&first_feed);
        commit(&first, "occupied", ordinal, vec![delivery.publications[0].clone()]);
        assert!(first_feed.next(Duration::ZERO).unwrap().is_none(), "occupancy is caught up");
        let delivery = take(&second_feed);
        if ordinal > 0 { assert_eq!(board(), vec![Some(ordinal - 1); 3], "survival owes the newest: the three wait at one shot"); }
        commit(&second, "survival", ordinal, vec![delivery.publications[0].clone()]);
        assert!(second_feed.next(Duration::ZERO).unwrap().is_none());
        assert_eq!(board(), vec![Some(ordinal); 3], "together");
    }
    commit(&source, "frames", 4, vec![]);
    commit(&first, "occupied", 4, vec![take(&first_feed).publications[0].clone()]);
    plane.seal(&source, json!({})).unwrap();
    assert!(matches!(first_feed.next(Duration::ZERO), Err(RuntimeError::Sealed)));
    drop(first_feed);
    plane.seal(&first, json!({})).unwrap();
    let last = take(&second_feed);
    assert_eq!(board(), vec![Some(3); 3], "survival owes the last shot: the ended ones wait with it");
    commit(&second, "survival", 4, vec![last.publications[0].clone()]);
    assert_eq!(board(), vec![Some(4); 3], "together");
}

/// A consumer that follows its source across that source's runs (a scan) is its member through
/// each of them: a restart leaves no run's pictures waiting for a feed that ended with the last.
#[test]
fn a_consumer_that_follows_its_source_owes_each_run_only_its_shot() {
    let (plane, schema) = (Runtime::new(), schema());
    let block = DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![0.0]).into(), Validity::Uniform(true), None).unwrap();
    let commit = |run: &Generation, signal: &str, ordinal: u64, parents: Vec<Arc<Publication>>|
        plane.commit(run, &Bundle { inputs: vec![Input::Event { signal: signal.into(), ordinal, data: block.clone(), origin: None, shot_time: None }], metadata: json!({}), parents }).unwrap();
    let follower = plane.follow("frames", false, ReadMode::Event, FOLLOW, Start::Current).unwrap();
    let scan = plane.begin_consuming("scan", declare("scan", &schema), json!({}), "frames".into(), None, Some(follower.ticket())).unwrap();
    let mut front = Front::default();
    let mut board = |source: &Generation| {
        let requests = [(source.clone(), Arc::<str>::from("frames"), None), (scan.clone(), Arc::<str>::from("scan"), None)];
        plane.read_coherent_views(&requests, &mut front).iter().map(|read| read.as_ref().ok().and_then(|read| read.key().ordinal)).collect::<Vec<_>>()
    };
    for round in 0..3u64 {
        let source = plane.begin("camera", declare("frames", &schema), json!({})).unwrap();
        for ordinal in 0..3 { commit(&source, "frames", ordinal, vec![]); }
        assert_eq!(board(&source)[0], Some(2), "round {round}: behind by more than the newest, it holds nothing back");
        let feed = next_run(&follower);
        for ordinal in 0..3 {
            let delivery = feed.next(Duration::ZERO).unwrap().expect("a delivery");
            commit(&scan, "scan", 3 * round + ordinal, vec![delivery.publications[0].clone()]);
        }
        assert!(feed.next(Duration::ZERO).unwrap().is_none());
        assert_eq!(board(&source), [Some(2), Some(3 * round + 2)], "round {round}: caught up");
        // One shot more, in its hands: the pair waits for the answer.
        commit(&source, "frames", 3, vec![]);
        assert_eq!(board(&source), [Some(2), Some(3 * round + 2)], "round {round}: it owes the newest alone");
        assert!(feed.next(Duration::ZERO).unwrap().is_some());
        assert!(feed.next(Duration::ZERO).unwrap().is_none());
        assert_eq!(board(&source)[0], Some(3), "round {round}: answered with nothing, it owes nothing");
        plane.seal(&source, json!({})).unwrap();
    }
}

/// A consumer of which nobody says how far it is (a plugin that takes its source's events itself) keeps its group until
/// it ends.
#[test]
fn a_consumer_with_no_known_follower_keeps_its_group_until_it_ends() {
    let (plane, schema) = (Runtime::new(), schema());
    let source = plane.begin("scan", declare("scan", &schema), json!({})).unwrap();
    let derived = plane.begin_consuming("fit", declare("fit", &schema), json!({}), "scan".into(), Some(source.id()), None).unwrap();
    let block = DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![0.0]).into(), Validity::Uniform(true), None).unwrap();
    let publish = |ordinal: u64| plane.commit(&source, &Bundle { inputs: vec![Input::Event { signal: "scan".into(), ordinal, data: block.clone(), origin: None, shot_time: None }], metadata: json!({}), parents: vec![] }).unwrap();
    publish(0);
    let first = plane.read_latest(&source, "scan").unwrap();
    plane.commit(&derived, &Bundle { inputs: vec![Input::Event { signal: "fit".into(), ordinal: 0, data: block.clone(), origin: None, shot_time: None }], metadata: json!({}), parents: vec![first] }).unwrap();
    publish(1);
    let requests = [(source.clone(), Arc::<str>::from("scan"), None), (derived.clone(), Arc::<str>::from("fit"), None)];
    let shown = || plane.read_coherent_views(&requests, &mut Front::default()).into_iter().map(|read| read.unwrap().key().ordinal.unwrap()).collect::<Vec<_>>();
    assert_eq!(shown(), [0, 0]);
    plane.seal(&derived, json!({})).unwrap();
    assert_eq!(shown(), [1, 0]);
}
