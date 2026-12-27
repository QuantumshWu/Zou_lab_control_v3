//! An exact dataset input a run takes itself: its source signal's events in order, one run of
//! the source after the other. A core service takes them natively (`next`), never through a
//! Python delivery; a plugin's `RunContext.next_input` gets them from `feed`. The Runtime's
//! own bounded queue is the only one.
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use std::time::{Duration, Instant};

use zlc_core::runtime::{Delivery, FollowerTicket, GenerationId, Read, RuntimeError};
use crate::{CallError, ErrorKind, Feed, Following, InputSpec, Source};

const CONTROL_SLICE: Duration = Duration::from_millis(20);

pub(crate) struct ExactInput { following: Following, current: Option<Source> }

/// What came of an exact input.
pub(crate) enum Step {
    Event(Arc<Delivery>),
    /// The source's run is over, or was before this one began: the next one takes its place.
    Over,
    Nothing,
}

pub(crate) fn check_stop(stop: &AtomicBool) -> Result<(), CallError> {
    if stop.load(Ordering::Acquire) { Err(CallError::new(ErrorKind::Cancelled, "the run was stopped")) } else { Ok(()) }
}

impl ExactInput {
    pub fn new(following: Following) -> Self { Self { following, current: None } }

    pub fn spec(&self) -> &InputSpec { &self.following.input }

    /// What its consumption is counted by, whichever run of its source it is at.
    pub fn ticket(&self) -> FollowerTicket { self.following.runs.ticket() }

    pub fn generation(&self) -> Option<GenerationId> { self.current.as_ref().map(|source| source.generation) }

    /// Called before requesting a new acquisition: every run the source has begun so far is let go, so the
    /// replaced one's end is not the new scan's, and so is what a processor is still to make of what was
    /// acquired before this; the new one is had from its first event.
    pub fn await_new_source(&mut self) -> Result<(), CallError> {
        self.current = None;
        self.following.skip().map_err(failure)
    }

    /// The next thing that comes, within `wait`. A run is read to its end before the next one is.
    pub fn step(&mut self, wait: Duration) -> Result<Step, RuntimeError> {
        if self.current.is_none() { self.current = self.following.next(wait)?; }
        match self.current.as_ref().map(|source| &source.feed) {
            None => return Ok(Step::Nothing),
            Some(Feed::Sealed(_)) => {}
            Some(Feed::Live(run)) => match run.next(wait) {
                Ok(Some(delivery)) => return Ok(Step::Event(delivery)),
                Ok(None) => return Ok(Step::Nothing),
                Err(RuntimeError::Sealed | RuntimeError::UnknownGeneration) => {}
                Err(error) => return Err(error),
            },
        }
        self.current = None;
        Ok(Step::Over)
    }

    /// One event, with its immutable payload and provenance still owned natively; None at the timeout. A source of
    /// which nothing more comes is an error, not a wait.
    pub fn next(&mut self, timeout: Duration, stop: &AtomicBool) -> Result<Option<Read>, CallError> {
        let deadline = Instant::now() + timeout;
        loop {
            check_stop(stop)?;
            // Asked before looking: whatever had come by then is there to be found.
            let rests = self.following.runs.at_rest();
            match self.step(deadline.saturating_duration_since(Instant::now()).min(CONTROL_SLICE)).map_err(failure)? {
                Step::Event(delivery) => {
                    let [read] = &*delivery.reads else {
                        return Err(CallError::new(ErrorKind::Invalid, "a core input needs one source publication per event"));
                    };
                    return Ok(Some(read.clone()));
                }
                Step::Over => {}
                Step::Nothing => {
                    if let Some(signal) = rests { return Err(CallError::new(ErrorKind::Failed, format!("nothing more comes of {signal}"))); }
                    if Instant::now() >= deadline { return Ok(None); }
                }
            }
        }
    }

    /// Clear only already-delivered history at a segment boundary. The first
    /// segment can request a bounded quiet period for legacy sources without an
    /// arm/drain acknowledgement. Later completed fires need no silence timer.
    pub fn drain(&mut self, quiet: Duration, stop: &AtomicBool) -> Result<usize, CallError> {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut dropped = 0;
        loop {
            check_stop(stop)?;
            if Instant::now() >= deadline {
                return Err(CallError::new(ErrorKind::Timeout, "the source did not become quiet before the scan segment"));
            }
            match self.next(quiet, stop)? {
                Some(_) => dropped += 1,
                None => return Ok(dropped),
            }
        }
    }
}

fn failure(error: RuntimeError) -> CallError {
    if error == RuntimeError::Closed { CallError::new(ErrorKind::StaleRun, "the input owner ended") }
    else { CallError::new(ErrorKind::Failed, format!("scan input: {error}")) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use zlc_core::{AnyBuffer, DType, OwnedBuffer};
    use zlc_core::dataset::{DataBlock, Validity};
    use zlc_core::runtime::{Bundle, Declaration, DeliveryPolicy, Generation, Input, ReadMode, Runtime, Start, Storage};
    use zlc_core::schema::{DatasetSchema, Domain, ValidityContract, ValueSchema};

    const SIGNAL: &str = "camera/data";

    fn schema() -> Arc<DatasetSchema> {
        let scalar = Domain::new(vec![1], vec![], vec![]).unwrap();
        DatasetSchema::new(scalar.clone(), scalar.clone(), scalar, ValueSchema::new(DType::F64, None, None, ValidityContract::Value).unwrap()).unwrap()
    }
    fn begin(runtime: &Runtime) -> Generation {
        runtime.begin("camera", vec![Declaration { signal: SIGNAL.into(), schema: schema(), storage: Storage::Latest }], json!({})).unwrap()
    }
    fn shot(runtime: &Runtime, run: &Generation, ordinal: u64) {
        let data = DataBlock::new(schema(), OwnedBuffer::from_vec(vec![ordinal as f64]).into(), Validity::Uniform(true), None).unwrap();
        runtime.commit(run, &Bundle { inputs: vec![Input::Event { signal: SIGNAL.into(), ordinal, data, origin: None, shot_time: None }],
            metadata: json!({}), parents: vec![] }).unwrap();
    }
    fn input(runtime: &Runtime) -> ExactInput {
        let runs = runtime.follow(SIGNAL, false, ReadMode::Event, DeliveryPolicy::Follow, Start::Current).unwrap();
        ExactInput::new(Following { runs: Arc::new(runs), standing: None, input: Arc::new(InputSpec { name: "source".into(), bundle: false }) })
    }
    fn value(read: &Read) -> f64 {
        let AnyBuffer::F64(values) = read.anchor().data().unwrap().values() else { panic!("dtype") };
        values.as_slice()[0]
    }

    #[test]
    fn a_requested_new_acquisition_does_not_inherit_the_old_sources_end() {
        let (runtime, stop) = (Runtime::new(), AtomicBool::new(false));
        let old = begin(&runtime);
        let mut input = input(&runtime);
        assert!(input.next(Duration::ZERO, &stop).unwrap().is_none());
        shot(&runtime, &old, 0);
        input.await_new_source().unwrap();
        runtime.seal(&old, json!({"status": "stopped"})).unwrap();
        let new = begin(&runtime);
        assert!(input.next(Duration::ZERO, &stop).unwrap().is_none(), "it has begun, and its shots are to come");
        shot(&runtime, &new, 5);
        shot(&runtime, &new, 6);
        let read = input.next(Duration::ZERO, &stop).unwrap().unwrap();
        assert_eq!((read.key().generation, value(&read)), (new.id(), 5.0), "had from its first event, however late it is asked for");
        assert_eq!(input.generation(), Some(new.id()));
        runtime.seal(&new, json!({"status": "completed"})).unwrap();
        assert_eq!(value(&input.next(Duration::ZERO, &stop).unwrap().unwrap()), 6.0, "its end comes after its last event");
        // It is over, and nobody has started another: there is nothing to wait for.
        let (asked, ended) = (Instant::now(), input.next(Duration::from_secs(5), &stop).err().unwrap().message);
        assert_eq!(ended, format!("nothing more comes of {SIGNAL}"));
        assert!(asked.elapsed() < Duration::from_secs(1), "{:?}", asked.elapsed());
        assert_eq!(input.drain(Duration::ZERO, &stop).err().unwrap().message, ended, "nor is there anything to fire for");
    }

    /// A source somebody makes of another: nothing more comes of it once that is over and all of it was gone through, be it
    /// that what was made of it came to nothing. One the Runtime knows nothing of yet may still be made.
    #[test]
    fn what_a_source_is_made_of_says_whether_more_of_it_comes() {
        const MADE: &str = "mean/value";
        let (runtime, stop) = (Runtime::new(), AtomicBool::new(false));
        let runs = |signal: &str| Arc::new(runtime.follow(signal, false, ReadMode::Event, DeliveryPolicy::Follow, Start::Current).unwrap());
        let input = |signal: &str| ExactInput::new(Following { runs: runs(signal), standing: None, input: Arc::new(InputSpec { name: "source".into(), bundle: false }) });
        let mut unknown = input("panel/region");
        assert!(unknown.next(Duration::ZERO, &stop).unwrap().is_none(), "nobody has published it: it may be a panel's to make");
        // A processor of the camera, whose run is to publish the source.
        let (maker, mut made) = (runs(SIGNAL), input(MADE));
        maker.makes([MADE.into()]);
        let camera = begin(&runtime);
        shot(&runtime, &camera, 0);
        let taken = maker.next(Duration::ZERO).unwrap().unwrap();
        assert!(made.next(Duration::ZERO, &stop).unwrap().is_none(), "it is at the camera's run");
        // It is done with that run and published nothing: the camera going on brings no more of it.
        drop(taken);
        runtime.seal(&camera, json!({"status": "stopped"})).unwrap();
        assert_eq!(made.next(Duration::from_secs(5), &stop).err().unwrap().message, format!("nothing more comes of {MADE}"));
    }

    /// A run of the source that ended, with another in its place, before its last events were read
    /// keeps them: the newer one is read after it.
    #[test]
    fn a_source_run_is_read_to_its_end_before_the_next_one() {
        let (runtime, stop) = (Runtime::new(), AtomicBool::new(false));
        let first = begin(&runtime);
        let mut input = input(&runtime);
        shot(&runtime, &first, 0);
        shot(&runtime, &first, 1);
        runtime.seal(&first, json!({"status": "stopped"})).unwrap();
        let second = begin(&runtime);
        shot(&runtime, &second, 0);
        let taken: Vec<_> = (0..3).map(|_| input.next(Duration::ZERO, &stop).unwrap().unwrap()).map(|read| (read.key().generation, value(&read))).collect();
        assert_eq!(taken, [(first.id(), 0.0), (first.id(), 1.0), (second.id(), 0.0)]);
    }

    #[test]
    fn stop_interrupts_waiting_for_a_run_that_has_not_begun() {
        let (runtime, stop) = (Runtime::new(), Arc::new(AtomicBool::new(false)));
        let (mut input, observed, started) = (input(&runtime), stop.clone(), Instant::now());
        let waiter = std::thread::spawn(move || input.next(Duration::from_secs(1), &observed));
        std::thread::sleep(Duration::from_millis(30));
        stop.store(true, Ordering::Release);
        let error = match waiter.join().unwrap() { Err(error) => error, Ok(_) => panic!("a stopped input kept waiting") };
        assert_eq!(error.kind, ErrorKind::Cancelled);
        assert!(started.elapsed() < Duration::from_millis(700));
    }
}
