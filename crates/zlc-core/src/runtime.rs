//! One atomic publication owner. Reads own immutable data; history is a lease,
//! not a plot feature, and display coalescing never rewrites scientific order.
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak, atomic::{AtomicBool, Ordering}, mpsc::{self, Receiver, SyncSender}};
use std::time::{Duration, Instant};
use serde_json::Value;
use uuid::Uuid;
use crate::acquisition::Builder;
use crate::dataset::DataBlock;
use crate::OwnedBuffer;
use crate::schema::{Axis, CodeBase, CodeMapping, Coordinate, Coordinates, DatasetSchema, Domain, DomainRole};
use crate::units::resolve_unit;
use crate::store::{DatasetStore, Placement, Snapshot};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GenerationId(Uuid);
impl GenerationId { pub fn as_uuid(&self) -> Uuid { self.0 } }

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PublicationKey {
    pub generation: GenerationId,
    pub signal: Arc<str>,
    pub revision: u64,
    /// A sample index exists only for an actual acquisition event: a dataset
    /// published whole may be of none.
    pub ordinal: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Storage { Latest, Finite, Snapshot }
pub struct Declaration { pub signal: Arc<str>, pub schema: Arc<DatasetSchema>, pub storage: Storage }

pub struct SignalDescription {
    pub generation: Generation, pub signal: Arc<str>, pub schema: Arc<DatasetSchema>,
    pub finite: bool, pub published: bool, pub sealed: bool,
    pub history_capable: bool, pub history_capacity: usize, pub retained_events: usize,
}

/// The handle of one run. What the run is made of goes with it: a derived run leaves with its source, and whoever has
/// a result of it on its way is told that, not that there never was such a run.
#[derive(Clone)]
pub struct Generation { id: GenerationId, owner: Arc<str>, source: Option<Arc<DerivedSource>> }
impl Generation {
    pub fn id(&self) -> GenerationId { self.id }
    pub fn owner(&self) -> &str { &self.owner }
}

pub struct RunRecord { pub generation: GenerationId, pub owner: Arc<str>, pub metadata: Value,
    /// Its place among the runs of this Runtime, in the order they began.
    begun: u64,
    /// When what it publishes was acquired, by the place of that acquisition's run: its own, or, of a run made of one
    /// run of its source, that one's.
    acquired: u64,
    /// The signal it was declared to be made of (`begin_derived`, `begin_consuming`).
    source: Option<Arc<DerivedSource>>,
    /// Set on a run that stands for a saved Figure (`begin_imported`).
    pub imported: Option<Arc<dyn ImportedRun>> }
/// The field of a provenance's run record that holds an imported run's saved history.
pub const IMPORTED_LINEAGE: &str = "zlc.figure.imported-lineage";
/// A saved Figure's history, kept behind one handle its datasets' runs share: readers of
/// run metadata (a selection's context, a plugin's read) never carry it. Only capturing a
/// provenance asks for it, as `{source, lineage}`.
pub trait ImportedRun: Send + Sync { fn saved_history(&self) -> Value; }
pub struct ParentRecord {
    pub key: PublicationKey,
    pub run: Arc<RunRecord>,
    pub event: Arc<EventRecord>,
}
pub struct EventRecord { pub metadata: Value, pub parents: Arc<[ParentRecord]> }
struct FiniteEvent {
    previous: Option<Arc<FiniteEvent>>,
    revision: u64,
    ordinal: Option<u64>,
    event: Arc<EventRecord>,
}
impl Drop for FiniteEvent {
    fn drop(&mut self) {
        let mut previous = self.previous.take();
        while let Some(entry) = previous {
            match Arc::try_unwrap(entry) {
                Ok(mut entry) => previous = entry.previous.take(),
                Err(_) => break,
            }
        }
    }
}

pub struct Publication {
    key: PublicationKey,
    data: Option<Arc<DataBlock>>,
    run: Arc<RunRecord>,
    event: Arc<EventRecord>,
    canonical: Option<Snapshot>,
    // An immutable prefix of the finite store's facts, pointing only into
    // the past: an old read cannot retain later events or their ancestors.
    events: Option<Arc<FiniteEvent>>,
    storage: Storage,
    /// The run-relative time of this shot, when its source stamps one.
    shot_time: Option<f64>,
    // History owns event pixels, not every upstream camera buffer. Only a
    // current head or an acquired Read pins this short-lived causal payloads.
    lineage: Weak<PayloadLineage>,
}
struct PayloadLineage { publications: HashMap<PublicationKey, Arc<Publication>> }
impl Publication {
    pub fn key(&self) -> &PublicationKey { &self.key }
    /// What who has it has seen of its signal.
    pub fn seen(&self) -> Seen { Seen { key: self.key.clone(), acquired: self.run.acquired } }
    pub fn data(&self) -> Option<&Arc<DataBlock>> { self.data.as_ref() }
    pub fn run(&self) -> &Arc<RunRecord> { &self.run }
    pub fn event(&self) -> &Arc<EventRecord> { &self.event }
    /// The dataset at this exact publication: a finite run's so far, of which data() is
    /// the part it added, or one published whole, which is all it says.
    pub fn canonical(&self) -> Option<&Snapshot> { self.canonical.as_ref() }
    /// What it says: its data, or its whole dataset.
    fn payload_bytes(&self) -> usize {
        self.data.as_ref().map_or_else(|| self.canonical.as_ref().map_or(0, Snapshot::payload_bytes), |data| data.payload_bytes())
    }
    pub fn storage(&self) -> Storage { self.storage }
    pub fn shot_time(&self) -> Option<f64> { self.shot_time }
}

pub enum Input {
    Event {
        signal: Arc<str>, ordinal: u64, data: Arc<DataBlock>,
        /// Finite acquisition placement in flat Repeat and Point carriers.
        origin: Option<[usize; 2]>,
        /// The shot's run-relative time in seconds (v2's `shot_time_seconds`).
        /// A signal stamps every shot or none; a stamped history window carries
        /// these as its shot-time coordinate of the source index.
        shot_time: Option<f64>,
    },
    /// A complete immutable dataset replaces a Snapshot output while keeping
    /// its real acquired placements. It is not an acquisition delta.
    Dataset { signal:Arc<str>, ordinal:Option<u64>, snapshot:Snapshot },
}
impl Input {
    fn signal(&self) -> &Arc<str> {match self {Self::Event{signal,..}|Self::Dataset{signal,..}=>signal}}
    fn ordinal(&self) -> Option<u64> {match self {Self::Event{ordinal,..}=>Some(*ordinal),Self::Dataset{ordinal,..}=>*ordinal}}
}
pub struct Bundle {
    pub inputs: Vec<Input>,
    pub metadata: Value,
    /// The actual immutable parents are the proof; no late lookup in a live
    /// history is needed. Outputs retain causal metadata, not ancestor pixels.
    pub parents: Vec<Arc<Publication>>,
}

pub struct Delivery {
    pub generation: GenerationId,
    /// Its commit's revision, or None for a current snapshot.
    pub revision: Option<u64>,
    pub publications: Arc<[Arc<Publication>]>,
    /// Reads are frozen under the commit lock, not resolved when dequeued.
    pub reads: Arc<[Read]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeError {
    InvalidDeclaration(String), OwnerRunning, SignalOwned(String), UnknownGeneration,
    Sealed, UnknownSignal(String), NoData, SchemaChanged(String), OutOfOrder(String),
    EmptyBundle, DuplicateSignal(String), InvalidMetadata, CounterExhausted,
    HistoryNotRetained, PublicationExpired, InvalidWindow,
    /// The run of its source that something derived is of stands no more: that began anew, or its signal left.
    SourceSuperseded,
    SubscriptionOverflow { events: usize, referenced_bytes: usize }, InvalidLayout(String), Closed,
}
/// As whoever reads the refusal is told it: an operator at a panel, an AI client, a plugin's log.
impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDeclaration(why) | Self::InvalidLayout(why) => f.write_str(why),
            Self::OwnerRunning => f.write_str("its publisher's run before this one has not ended"),
            Self::SignalOwned(signal) => write!(f, "{signal} is published by another run"),
            Self::UnknownGeneration => f.write_str("the data of that run is no longer held"),
            Self::Sealed => f.write_str("the run has ended"),
            Self::UnknownSignal(signal) => write!(f, "the run publishes no signal {signal}"),
            Self::NoData => f.write_str("nothing has been published yet"),
            Self::SchemaChanged(signal) => write!(f, "the axes, units or data type of {signal} are not those its run declared"),
            Self::OutOfOrder(signal) => write!(f, "{signal} was published out of order"),
            Self::EmptyBundle => f.write_str("no signal is named"),
            Self::DuplicateSignal(signal) => write!(f, "{signal} is named twice"),
            Self::InvalidMetadata => f.write_str("the metadata is not an object"),
            Self::CounterExhausted => f.write_str("the count of publications is at its end"),
            Self::HistoryNotRetained => f.write_str("no history of that length is kept of the signal"),
            Self::PublicationExpired => f.write_str("that publication is no longer held"),
            Self::InvalidWindow => f.write_str("the length asked for is out of range"),
            Self::SourceSuperseded => f.write_str("the run it was derived from has been replaced by a newer one"),
            Self::SubscriptionOverflow { events, referenced_bytes } =>
                write!(f, "the reader fell behind: {events} publications ({} MiB) waited for it", referenced_bytes >> 20),
            Self::Closed => f.write_str("the program is closing"),
        }
    }
}
impl std::error::Error for RuntimeError {}
type Result<T> = std::result::Result<T, RuntimeError>;

#[derive(Clone, Copy)]
pub enum DeliveryPolicy {
    Latest,
    /// Payload bounds deduplicate DataBlock owners. An event counts the blocks
    /// it pins itself (with its causal closure), never the finite prefix its
    /// run's store already holds. Overflow fails this subscription without
    /// stalling the producer.
    Exact { max_events: usize, max_referenced_bytes: usize },
    /// v2's exact follow queue: at most 1024 events pending, pinning at most
    /// max(128 MiB, 32 × its first event's payload).
    Follow,
}
const FOLLOW_EVENTS: usize = 1024;
const FOLLOW_BYTES: u128 = 128 << 20;
const FOLLOW_FIRST_EVENTS: u128 = 32;
#[derive(Clone, Copy)]
pub enum Start {
    Next, Current,
    /// Every event a finite run has committed, in commit order, then the live
    /// ones (v2's exact follow of a finite run); otherwise as Current.
    Replay,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadMode { Event, Dataset, Window(usize) }
pub struct ReadRequest { pub signal: Arc<str>, pub mode: ReadMode }

/// Fixed relative-index window. Missing ordinals remain holes; acquiring a
/// lease or enlarging one cannot manufacture earlier samples.
pub struct WindowRead {
    pub latest: PublicationKey,
    pub width: usize,
    pub view_epoch: u64,
    pub schema: Arc<DatasetSchema>,
    entries: Arc<[Arc<Publication>]>,
}

/// A self-owned scientific read. Display selects canonical finite data, while
/// exact processors can explicitly keep the individual Event.
#[derive(Clone)]
pub enum ReadKind {
    Event(Arc<Publication>), Canonical(Arc<Publication>), Window(Arc<WindowRead>),
}
impl ReadKind {
    /// Visit the metadata roots actually represented by this read. For a finite
    /// prefix these are newest first; a consumer that recognizes a previously
    /// visited immutable prefix can stop by returning false.
    pub fn visit_record_roots(&self, mut visit: impl FnMut(&Arc<str>, &Arc<RunRecord>, &Arc<EventRecord>) -> bool) {
        match self {
            Self::Window(window) => {
                for entry in window.entries().iter().rev() {
                    if !visit(&entry.key.signal, entry.run(), entry.event()) { break; }
                }
            }
            Self::Event(publication) | Self::Canonical(publication) => {
                if !visit(&publication.key.signal, publication.run(), publication.event()) { return; }
                if matches!(self, Self::Canonical(_)) {
                    let mut entry = publication.events.as_deref();
                    while let Some(fact) = entry {
                        if !Arc::ptr_eq(&fact.event, publication.event()) && !visit(&publication.key.signal, publication.run(), &fact.event) { break; }
                        entry = fact.previous.as_deref();
                    }
                }
            }
        }
    }
}
#[derive(Clone)]
pub struct Read { kind: ReadKind, _lineage: Option<Arc<PayloadLineage>> }
impl Read {
    fn new(kind: ReadKind) -> Self {
        let anchor = match &kind {ReadKind::Event(event)|ReadKind::Canonical(event)=>event,
            ReadKind::Window(window)=>window.entries.last().expect("window has an anchor")};
        Self {_lineage:anchor.lineage.upgrade(),kind}
    }
    /// What one publication says: its data, or the whole dataset it puts in place of the one before.
    pub fn from_event(event:Arc<Publication>) -> Self {
        Self::new(if event.data.is_some() {ReadKind::Event(event)} else {ReadKind::Canonical(event)})
    }
    pub fn from_canonical(event:Arc<Publication>) -> Self {Self::new(ReadKind::Canonical(event))}
    pub fn from_window(window:Arc<WindowRead>) -> Self {Self::new(ReadKind::Window(window))}
    pub fn kind(&self) -> &ReadKind {&self.kind}
    pub fn anchor(&self) -> &Arc<Publication> {match &self.kind {
        ReadKind::Event(event)|ReadKind::Canonical(event)=>event,
        ReadKind::Window(window)=>window.entries.last().expect("window has an anchor"),
    }}
    /// Scientific shot identity for presentation cohorts. A history read is
    /// anchored at its newest event, not every retained row of the window.
    pub fn shot_roots(&self) -> HashSet<EventIdentity> {
        causal_events(self.anchor(),true)
    }
    pub fn schema(&self) -> &Arc<DatasetSchema> {
        match &self.kind {
            ReadKind::Event(event) => event.data.as_ref().expect("checked event payload").schema(),
            ReadKind::Canonical(event) => event.canonical.as_ref().expect("canonical read").schema(),
            ReadKind::Window(window) => &window.schema,
        }
    }
    pub fn key(&self) -> &PublicationKey {
        self.anchor().key()
    }
    pub fn repeat_counts(&self) -> Vec<usize> {
        if let ReadKind::Canonical(event) = &self.kind { return event.canonical().unwrap().repeat_counts().to_vec(); }
        let domain = self.schema().domain(DomainRole::Repeat);
        domain.coordinate_counts(domain.size() - 1, 0..domain.size())
    }
    pub fn same_read(&self, other: &Self) -> bool {
        match (&self.kind,&other.kind) {
            (ReadKind::Event(left),ReadKind::Event(right)) | (ReadKind::Canonical(left),ReadKind::Canonical(right)) => Arc::ptr_eq(left,right),
            (ReadKind::Window(left),ReadKind::Window(right)) => Arc::ptr_eq(left,right)
                || (left.latest==right.latest && left.width==right.width && left.view_epoch==right.view_epoch
                    && Arc::ptr_eq(&left.schema,&right.schema) && left.entries.len()==right.entries.len()
                    && left.entries.iter().zip(right.entries.iter()).all(|(left,right)|Arc::ptr_eq(left,right))),
            _ => false,
        }
    }
    pub fn is_complete_dataset(&self) -> bool {
        match &self.kind {
            ReadKind::Event(event) => event.storage == Storage::Snapshot,
            ReadKind::Canonical(_) | ReadKind::Window(_) => true,
        }
    }
    /// The causal facts a saved Figure keeps: each publication with its run and
    /// event records and parents; a window also holds every member, each run and event once.
    pub fn provenance(&self) -> Value {
        fn record(key:&PublicationKey, run:&RunRecord, event:&EventRecord) -> Value {
            let mut metadata = run.metadata.clone();
            if let Some(imported) = &run.imported { metadata[IMPORTED_LINEAGE] = imported.saved_history(); }
            serde_json::json!({"publication":{"stream":run.owner.as_ref(),"generation":key.generation.as_uuid().to_string(),"signal":key.signal.as_ref(),
                "revision":key.revision,"ordinal":key.ordinal},"run":metadata,"event":event.metadata,
                "parents":event.parents.iter().map(|parent|record(&parent.key,&parent.run,&parent.event)).collect::<Vec<_>>()})
        }
        /// Each run and each event once, parents before their children.
        #[derive(Default)]
        struct Events { table: Builder, runs: HashMap<GenerationId,usize>, known: HashMap<PublicationKey,usize> }
        impl Events {
            fn add(&mut self, key: &PublicationKey, run: &RunRecord, event: &EventRecord) -> usize {
                if let Some(index) = self.known.get(key) { return *index; }
                let run_index = match self.runs.get(&key.generation) {
                    Some(index) => *index,
                    None => {
                        let index = self.table.run(&run.owner,&key.generation.as_uuid().to_string(),&run.metadata);
                        self.runs.insert(key.generation,index);
                        index
                    }
                };
                let parents: Vec<_> = event.parents.iter().map(|parent| self.add(&parent.key,&parent.run,&parent.event)).collect();
                let index = self.table.event(run_index,&key.signal,key.revision,key.ordinal,&event.metadata,&parents);
                self.known.insert(key.clone(),index);
                index
            }
        }
        fn acquisition(entries: impl IntoIterator<Item=(PublicationKey, Arc<RunRecord>, Arc<EventRecord>, [usize;2], [usize;2])>) -> Value {
            let mut events = Events::default();
            for (key,run,event,origin,extent) in entries {
                let index = events.add(&key,&run,&event);
                events.table.range(index,origin,extent);
            }
            events.table.finish()
        }
        match &self.kind {
            ReadKind::Event(event) => record(&event.key,&event.run,&event.event),
            ReadKind::Canonical(event) => {
                let mut value = record(&event.key,&event.run,&event.event);
                if let Some(canonical) = event.canonical.as_ref().filter(|_|event.storage == Storage::Finite) {
                    let mut facts = Vec::with_capacity(canonical.segment_count());
                    let mut head = event.events.as_deref();
                    while let Some(fact) = head { facts.push(fact); head = fact.previous.as_deref(); }
                    let entries: Vec<_> = canonical.segments().zip(facts.into_iter().rev())
                        .map(|(segment,fact)| (PublicationKey {generation:event.key.generation,
                            signal:event.key.signal.clone(),revision:fact.revision,ordinal:fact.ordinal}, event.run.clone(),fact.event.clone(),segment.origin(),segment.extent())).collect();
                    value["acquisition"] = acquisition(entries);
                }
                value
            },
            ReadKind::Window(window) => {
                let latest = window.entries.last().expect("window has an anchor");
                let mut value = record(&latest.key,&latest.run,&latest.event);
                let mut events = Events::default();
                let members: Vec<_> = window.entries.iter().map(|event|events.add(&event.key,&event.run,&event.event)).collect();
                value["window"] = crate::acquisition::window(window.width,&members,events.table);
                value
            }
        }
    }
}
impl WindowRead {
    pub fn entries(&self) -> &[Arc<Publication>] { &self.entries }
    pub fn relative_index(&self, publication: &Publication) -> Option<i128> {
        (publication.key.generation == self.latest.generation && publication.key.signal == self.latest.signal)
            .then_some(())?;
        Some(i128::from(publication.key.ordinal?) - i128::from(self.latest.ordinal?))
    }
    pub fn at(&self, relative: i128) -> Option<&Arc<Publication>> {
        if relative > 0 || relative <= -(self.width as i128) { return None; }
        let ordinal = i128::from(self.latest.ordinal?) + relative;
        let ordinal = u64::try_from(ordinal).ok()?;
        self.entries.binary_search_by_key(&Some(ordinal), |p| p.key.ordinal).ok().map(|i| &self.entries[i])
    }
    /// Repeat/Point origins for this immutable segment in the effective schema.
    /// The scalar source index is already an ordinary logical axis there.
    pub fn placement(&self, publication: &Publication) -> Option<[usize; 2]> {
        let relative = self.relative_index(publication)?;
        if relative > 0 || relative <= -(self.width as i128) { return None; }
        let slot = (self.width as i128 - 1 + relative) as usize;
        Some([0, slot * publication.data.as_ref()?.schema().domain(DomainRole::Point).size()])
    }
}

/// What a same-shot route's output keeps of its recent shots, apart from any panel's
/// window, so its group can be shown at a slower member's shot (`coherent_front`):
/// shots, and event bytes (a route deriving whole camera frames keeps fewer).
const GROUP_SHOTS: usize = 64;
const GROUP_BYTES: usize = 64 << 20;

struct Signal {
    schema: Arc<DatasetSchema>, latest: Option<Arc<Publication>>,
    last_ordinal: Option<u64>,
    head: Option<Arc<PayloadLineage>>,
    history: VecDeque<Arc<Publication>>, demands: BTreeMap<u64, usize>,
    /// A same-shot route's output's recent publications (None: not a route's).
    recent: Option<VecDeque<Arc<Publication>>>,
    views: HashMap<usize, Weak<WindowRead>>, view_epoch: u64,
    window_schemas: HashMap<usize, Arc<DatasetSchema>>, history_axis: Arc<str>,
    /// The shot-time coordinate of `history_axis` in a stamped window.
    time_axis: Arc<str>,
    /// Whether this signal's shots carry their time, fixed by its first event.
    stamped: Option<bool>,
    store: Option<DatasetStore>, history_capable: bool,
    /// Each event the finite store holds, in its segment order: what a replay delivers.
    events: Vec<Arc<FiniteEvent>>,
}
impl Signal {
    fn storage(&self) -> Storage {
        if self.store.is_some() { Storage::Finite } else if self.history_capable { Storage::Latest } else { Storage::Snapshot }
    }
    fn capacity(&self) -> usize { self.demands.values().copied().max().unwrap_or(0) }
    /// Whether a window of `width` shots is kept: the longest that was asked for holds every shorter one.
    fn keeps(&self, width: usize) -> Result<()> {
        if width > self.capacity().max(1) { Err(RuntimeError::HistoryNotRetained) } else { Ok(()) }
    }
    /// The finite run's committed events from its store, each with its own block and
    /// record (v2 replayed its commit chunks); the canonical layout is the run's now.
    fn replay(&self, generation: GenerationId, name: &Arc<str>, run: &Arc<RunRecord>) -> Vec<Arc<Publication>> {
        let Some(canonical) = self.store.as_ref().map(DatasetStore::snapshot) else { return Vec::new() };
        canonical.segments().zip(&self.events).map(|(segment, fact)| Arc::new(Publication {
            key: PublicationKey { generation, signal: name.clone(), revision: fact.revision, ordinal: fact.ordinal },
            data: Some(segment.data().clone()), run: run.clone(), event: fact.event.clone(), canonical: Some(canonical.clone()),
            events: self.events.last().cloned(), storage: Storage::Finite, shot_time: None, lineage: Weak::new() })).collect()
    }
    fn keep_recent(&mut self, publication: &Arc<Publication>, garbage: &mut Vec<Arc<Publication>>) {
        let Some(recent) = &mut self.recent else { return };
        recent.push_back(publication.clone());
        let mut bytes = 0;
        let kept = recent.iter().rev().take(GROUP_SHOTS).take_while(|publication| {
            bytes += publication.payload_bytes();
            bytes <= GROUP_BYTES
        }).count();
        while recent.len() > kept.max(1) { garbage.push(recent.pop_front().unwrap()); }
    }
    fn trim(&mut self, garbage: &mut Vec<Arc<Publication>>) -> bool {
        let capacity = self.capacity();
        let Some(latest) = &self.latest else { return false; };
        let count = self.history.len();
        let start = latest.key.ordinal.map(|ordinal| ordinal.saturating_sub(capacity.saturating_sub(1) as u64));
        while self.history.front().is_some_and(|p| capacity == 0 || p.key.ordinal < start) {
            garbage.push(self.history.pop_front().unwrap());
        }
        let trimmed = count != self.history.len();
        if trimmed { self.views.clear(); }
        self.views.retain(|width, _| *width == 1 || self.demands.values().any(|value| value == width));
        self.window_schemas.retain(|width, _| *width == 1 || self.demands.values().any(|value| value == width));
        trimmed
    }
}

/// A latest event under its declaration: the declared schema object when equal,
/// else its own when the generation holds it (`DatasetSchema::holds`).
fn admit_block(data: &Arc<DataBlock>, declared: &Arc<DatasetSchema>) -> Option<Arc<DataBlock>> {
    data.with_schema(declared.clone()).ok().or_else(|| declared.holds(data.schema()).then(|| data.clone()))
}

/// The schema of an unstamped window of `width` shots, built once per width.
fn history_schema(signal: &mut Signal, width: usize) -> Result<Arc<DatasetSchema>> {
    if let Some(schema) = signal.window_schemas.get(&width) { return Ok(schema.clone()); }
    let schema = indexed_schema(signal, width, None).map_err(RuntimeError::InvalidLayout)?;
    signal.window_schemas.insert(width,schema.clone());
    Ok(schema)
}

/// The schema of this window: a stamped signal's window IS its shot times
/// (v2's `_indexed_schema`), so it is built anew for each window it reads.
fn window_schema_of(signal: &mut Signal, width: usize, latest: u64, entries: &[Arc<Publication>]) -> Result<Arc<DatasetSchema>> {
    if signal.stamped != Some(true) { return history_schema(signal,width); }
    let times = slot_times(width, latest, entries).map_err(RuntimeError::InvalidLayout)?;
    indexed_schema(signal, width, Some(&times)).map_err(RuntimeError::InvalidLayout)
}

/// v2's `_row_times`: a distinct, ordered time for every slot of a stamped
/// window. A held shot has its own; a hole between two held shots lies on the
/// line between them, and a hole before the first held shot one representable
/// double before it. A hole's rows are invalid and never drawn, so its time
/// only has to be what an axis coordinate must be: unique and in order.
fn slot_times(width: usize, latest: u64, entries: &[Arc<Publication>]) -> std::result::Result<Vec<f64>, String> {
    let mut times = vec![None; width];
    for entry in entries {
        let behind = entry.key.ordinal.and_then(|ordinal| latest.checked_sub(ordinal)).ok_or("A window member lies after its anchor")?;
        let slot = (width - 1).checked_sub(usize::try_from(behind).map_err(|_| "Window offset overflows")?).ok_or("A window member lies outside its window")?;
        times[slot] = Some(entry.shot_time.ok_or("A stamped signal holds an unstamped shot")?);
    }
    let held: Vec<usize> = (0..width).filter(|slot| times[*slot].is_some()).collect();
    let first = *held.first().ok_or("A stamped window holds at least its newest shot")?;
    let mut filled: Vec<f64> = times.iter().map(|time| time.unwrap_or(0.0)).collect();
    for slot in (0..first).rev() { filled[slot] = filled[slot + 1].next_down(); }
    for pair in held.windows(2) {
        let (before, after) = (pair[0], pair[1]);
        let span = (after - before) as f64;
        for slot in before + 1..after {
            filled[slot] = filled[before] + (filled[after] - filled[before]) * (slot - before) as f64 / span;
        }
    }
    Ok(filled)
}

/// v2's `_indexed_schema`: `width` source events side by side on the Point
/// carrier, keyed by their relative source index. A stamped window adds the
/// shot time as an alternative coordinate of that index, and places each
/// shot's own sample-time axis at its shot time, so a waveform's samples read
/// on one continuous time axis across the window.
fn indexed_schema(signal: &Signal, width: usize, times: Option<&[f64]>) -> std::result::Result<Arc<DatasetSchema>, String> {
    let source = &signal.schema;
    let point = source.domain(DomainRole::Point);
    let size = point.size().checked_mul(width).ok_or("History point carrier size overflows")?;
    let index = Axis::new(signal.history_axis.clone(), "source index".into(), "primary-index".into(),
        Coordinates::Index { origin: 1 - width as i128, len: width }, None, None, None, None)?;
    let shots = CodeMapping::new(CodeBase::Range {start:0,step:1,len:width},point.size(),1)?;
    let mut axes = vec![index];
    let mut mappings = vec![shots.clone()];
    if let Some(times) = times {
        axes.push(Axis::new(signal.time_axis.clone(), "shot time".into(), "shot-time".into(),
            Coordinates::Numeric(OwnedBuffer::from_vec(times.to_vec()).into()), Some("s".into()), None, None,
            Some(signal.history_axis.clone()))?);
        mappings.push(shots);
    }
    for axis in point.axes() {
        let mapping = point.mapping(axis.id()).ok_or("Source axis lacks its mapping")?;
        if let Some(times) = times.filter(|_| axis.role() == "sample-time") {
            let codes: Vec<usize> = (0..point.size()).map(|row| mapping.code(row).ok_or("Source axis code lies outside its carrier"))
                .collect::<std::result::Result<_, _>>()?;
            let offsets = codes.iter().map(|code| match axis.coordinate(*code) {
                Some(Coordinate::Integer(value)) => Ok(value as f64),
                Some(Coordinate::Real(value)) => Ok(value),
                _ => Err("Sample-time coordinates must be real numbers"),
            }).collect::<std::result::Result<Vec<f64>, _>>()?;
            let second = resolve_unit("s", None).map_err(|error| error.to_string())?;
            let unit = resolve_unit(axis.unit().ok_or("A sample-time axis needs a time unit")?, None).map_err(|error| error.to_string())?;
            let origins = times.iter().map(|time| second.convert_value_to(*time, &unit))
                .collect::<std::result::Result<Vec<f64>, _>>().map_err(|error| error.to_string())?;
            let labels = axis.labels().map(|labels| (0..width).flat_map(|_| codes.iter().map(|code| labels[*code].clone())).collect());
            axes.push(Axis::new(axis.id().into(), axis.name().into(), axis.role().into(),
                Coordinates::OriginsAndOffsets { origins: OwnedBuffer::from_vec(origins), offsets: OwnedBuffer::from_vec(offsets) },
                axis.unit().map(Arc::from), axis.coordinate_frame().map(Arc::from), labels, None)?);
            mappings.push(CodeMapping::new(CodeBase::Range {start:0,step:1,len:size},1,1)?);
            continue;
        }
        axes.push(axis.clone());
        let base = match mapping.base() {
            CodeBase::Range {start,step,len} => CodeBase::Range {start:*start,step:*step,len:*len},
            CodeBase::Explicit(values) => CodeBase::Explicit(values.clone()),
        };
        mappings.push(CodeMapping::new(base, mapping.inner(),
            mapping.outer().checked_mul(width).ok_or("History mapping size overflows")?)?);
    }
    DatasetSchema::new(source.domain(DomainRole::Repeat).clone(), Domain::new(vec![size],axes,mappings)?,
        source.domain(DomainRole::Cell).clone(), source.value().clone())
}

fn validate_retention(signal: &Signal, width: usize) -> Result<()> {
    if !signal.history_capable {
        return Err(RuntimeError::InvalidLayout("This signal publishes a complete dataset; indexed history requires a latest-event declaration".into()));
    }
    // A lease must not succeed and start retaining pixels if its effective
    // layout can never be read. This check needs no coordinate expansion.
    if signal.schema.value_len().checked_mul(width).is_none()
        || signal.schema.component_mask_len().checked_mul(width).is_none() {
        return Err(RuntimeError::InvalidLayout("History shape overflows addressable storage".into()));
    }
    if [DomainRole::Repeat,DomainRole::Point,DomainRole::Cell].iter().any(|role|
        [&signal.history_axis, &signal.time_axis].iter().any(|id| signal.schema.domain(*role).axis(id).is_some())) {
        return Err(RuntimeError::InvalidLayout("History axis identity collides with a declared source axis".into()));
    }
    Ok(())
}

fn window_read(signal: &mut Signal, width: usize) -> Result<Arc<WindowRead>> {
    validate_window(width)?;
    validate_retention(signal,width)?;
    signal.keeps(width)?;
    if let Some(view) = signal.views.get(&width).and_then(Weak::upgrade) { return Ok(view); }
    let latest = signal.latest.as_ref().ok_or(RuntimeError::NoData)?.key.clone();
    let start = Some(latest.ordinal.ok_or(RuntimeError::NoData)?.saturating_sub(width as u64 - 1));
    let entries: Arc<[_]> = if width == 1 { signal.latest.iter().cloned().collect() }
        else { signal.history.iter().filter(|p| p.key.ordinal >= start).cloned().collect() };
    let schema = window_schema_of(signal, width, latest.ordinal.ok_or(RuntimeError::NoData)?, &entries)?;
    let view = Arc::new(WindowRead { latest, width, view_epoch: signal.view_epoch, schema, entries });
    signal.views.insert(width, Arc::downgrade(&view));
    Ok(view)
}

fn window_read_at(signal:&mut Signal,width:usize,anchor:&Arc<Publication>) -> Result<Arc<WindowRead>> {
    if signal.latest.as_ref().is_some_and(|latest|latest.key==anchor.key) {return window_read(signal,width);}
    validate_window(width)?;
    validate_retention(signal,width)?;
    signal.keeps(width)?;
    let start=Some(anchor.key.ordinal.ok_or(RuntimeError::NoData)?.saturating_sub(width as u64-1));
    // The historical anchor itself must still be materializable. A retained
    // display picture is not permission to silently substitute a newer shot.
    if width>1 && !signal.history.iter().any(|event|event.key==anchor.key) {return Err(RuntimeError::PublicationExpired);}
    let entries:Vec<_>=if width==1 {vec![anchor.clone()]} else {
        signal.history.iter().filter(|event|event.key.ordinal>=start && event.key.ordinal<=anchor.key.ordinal).cloned().collect()
    };
    let schema=window_schema_of(signal,width,anchor.key.ordinal.ok_or(RuntimeError::NoData)?,&entries)?;
    Ok(Arc::new(WindowRead {latest:anchor.key.clone(),width,view_epoch:signal.view_epoch,schema,entries:entries.into()}))
}

fn dataset_read(event:Arc<Publication>) -> Read {
    if event.canonical.is_some() {Read::from_canonical(event)} else {Read::from_event(event)}
}

pub type EventIdentity=(GenerationId,u64);
fn event_identity(key:&PublicationKey) -> EventIdentity {(key.generation,key.revision)}
/// Every event a publication stems from, itself among them, once each: its key, its run and its record.
fn visit_causes(publication:&Publication,mut visit:impl FnMut(&PublicationKey,&RunRecord,&EventRecord)) {
    let mut seen=HashSet::new();let mut pending=vec![(&publication.key,&*publication.run,&*publication.event)];
    while let Some((key,run,event))=pending.pop() {
        if !seen.insert(event_identity(key)) {continue;}
        visit(key,run,event);
        pending.extend(event.parents.iter().map(|parent|(&parent.key,&*parent.run,&*parent.event)));
    }
}
fn causal_events(publication:&Publication,roots_only:bool) -> HashSet<EventIdentity> {
    let mut result=HashSet::new();
    visit_causes(publication,|key,_,event|if !roots_only || event.parents.is_empty() {result.insert(event_identity(key));});
    result
}
/// What a read is made of: the signals the runs it stems from were declared to be of, and the newest shot of each source,
/// by the source's owner: the run, in the order they began, and the event in it.
struct Origin {signals:HashSet<Arc<str>>,newest:HashMap<Arc<str>,(u64,u64)>}
fn origin(read:&Read) -> Origin {
    let mut origin=Origin {signals:HashSet::new(),newest:HashMap::new()};
    visit_causes(read.anchor(),|key,run,event| {
        // Not the parents its events name: of a source's outputs a result names whichever came to it first.
        origin.signals.extend(run.source.as_ref().map(|source|source.signal.clone()));
        if event.parents.is_empty() {
            let shot=origin.newest.entry(run.owner.clone()).or_insert((0,0));
            *shot=(*shot).max((run.begun,key.revision));
        }
    });
    origin
}
/// Whether `next` is what `shown` is, made of the same signals, of an older shot of one of its sources: of the same run,
/// or of one before.
fn goes_back(shown:&Read,next:&Read) -> bool {
    let (shown,next)=(origin(shown),origin(next));
    shown.signals==next.signals
        && next.newest.iter().any(|(source,shot)|shown.newest.get(source).is_some_and(|shown|shot<shown))
}

fn ancestry(publication:&Arc<Publication>) -> Option<HashMap<Arc<str>,Read>> {
    let mut candidates:HashMap<Arc<str>,Vec<Arc<Publication>>>=HashMap::new();
    if let Some(lineage)=publication.lineage.upgrade() {
        for value in lineage.publications.values() {candidates.entry(value.key.signal.clone()).or_default().push(value.clone());}
    } else {candidates.insert(publication.key.signal.clone(),vec![publication.clone()]);}
    candidates.into_iter().map(|(name,values)| {
        let chosen=if values.len()==1 {values.first()} else {values.iter().find(|candidate| {
            let reachable=causal_events(candidate,false);
            values.iter().all(|value|reachable.contains(&event_identity(&value.key)))
        })}?;
        Some((name,dataset_read(chosen.clone())))
    }).collect()
}

/// One surface's last complete same-shot selection (v2 `previous_front`): what
/// it keeps showing while a component's new shot is still being derived. Each
/// board owns its own, so what another surface reads never changes this one.
#[derive(Default)]
pub struct Front {
    selected: HashMap<Arc<str>,Read>,
    /// The windows it was shown in: a group kept at a run its signal has replaced since
    /// is shown in them again (that run's history went with it).
    windows: HashMap<(Arc<str>,usize),Read>,
}

/// The shot a group's leaves are shown at: theirs when they agree; else, when each
/// stems from one shot of one source run, the slowest leaf's.
fn group_shot<'a>(newest:impl Iterator<Item=Option<&'a Read>>) -> Option<HashSet<EventIdentity>> {
    let shots=newest.map(|read|read.map(Read::shot_roots)).collect::<Option<Vec<_>>>()?;
    let first=shots.first()?;
    if shots.iter().all(|shot|shot==first) {return Some(first.clone());}
    let roots=shots.iter().map(|shot|(shot.len()==1).then(||*shot.iter().next().unwrap())).collect::<Option<Vec<_>>>()?;
    if roots.iter().any(|(generation,_)|*generation!=roots[0].0) {return None;}
    roots.iter().min_by_key(|(_,revision)|*revision).map(|root|HashSet::from([*root]))
}

/// Pure requested-component selection, following v2 front.build_front. The
/// registry owns payload lifetime; this algorithm only reads what is retained.
fn coherent_front(state:&State,requests:&[(Generation,Arc<str>,Option<usize>)],previous:&Front) -> HashMap<Arc<str>,Read> {
    let mut latest=HashMap::new();
    let mut retained=HashMap::new();
    let mut adjacency:HashMap<Arc<str>,HashSet<Arc<str>>>=HashMap::new();
    let mut source_by_output=HashMap::new();
    let mut bundles:HashMap<EventIdentity,HashSet<Arc<str>>>=HashMap::new();
    let mut bundle_of=HashMap::new();
    for run in state.runs.values() {
        // v2 uses the owner's active declarations for ancestor membership:
        // a processor of counts is also a descendant of its occupied sibling,
        // even while only one of those outputs has a newer partial commit.
        let names=Arc::new(run.signals.iter().filter(|(_,signal)|!run.sealed || signal.latest.is_some())
            .map(|(name,_)|name.clone()).collect::<HashSet<_>>());
        for name in names.iter() {bundle_of.insert(name.clone(),names.clone());}
        let route=run.source().filter(|source|joins_its_source(state,run,source));
        for (name,signal) in &run.signals {
            retained.insert(name.clone(),signal);
            if let Some(event)=&signal.latest {
                latest.insert(name.clone(),dataset_read(event.clone()));
                bundles.entry(event_identity(&event.key)).or_default().insert(name.clone());
            }
            if let Some(source)=route {
                source_by_output.insert(name.clone(),source.signal.clone());
                adjacency.entry(name.clone()).or_default().insert(source.signal.clone());
                adjacency.entry(source.signal.clone()).or_default().insert(name.clone());
            }
        }
    }
    for names in bundles.values() {
        for name in names {adjacency.entry(name.clone()).or_default().extend(names.iter().filter(|other|*other!=name).cloned());}
    }
    let requested:HashSet<_>=requests.iter().filter(|(generation,name,_)|state.signals.get(name)==Some(&generation.id))
        .map(|(_,name,_)|name.clone()).collect();
    let windowed:HashSet<_>=requests.iter().filter(|(_,_,width)|width.is_some_and(|width|width>1)).map(|(_,name,_)|name.clone()).collect();
    let mut pending=requested.clone();let mut selected=latest.clone();
    let is_ancestor=|ancestor:&Arc<str>,descendant:&Arc<str>| {
        let mut seen=HashSet::new();let mut current=descendant;
        while let Some(parent)=source_by_output.get(current) {
            if !seen.insert(current.clone()) {break;}
            if parent==ancestor || bundle_of.get(parent).is_some_and(|names|names.contains(ancestor)) {return true;}
            current=parent;
        }
        false
    };
    while let Some(seed)=pending.iter().next().cloned() {
        let mut component=HashSet::new();let mut stack=vec![seed];
        while let Some(name)=stack.pop() {
            if !state.signals.contains_key(&name) || !component.insert(name.clone()) {continue;}
            if let Some(neighbours)=adjacency.get(&name) {stack.extend(neighbours.iter().cloned());}
        }
        pending.retain(|name|!component.contains(name));
        let required:Vec<_>=component.intersection(&requested).cloned().collect();
        let leaves:Vec<_>=required.iter().filter(|name|!required.iter().any(|other|other!=*name && is_ancestor(name,other))).collect();
        // Every leaf at one shot: the slowest leaf's, the others read at it from what
        // they keep. (v2 kept the last group until every newest agreed, which a
        // member answering at display cadence beside per-shot processors never lets
        // happen: the board stood still while acquiring.)
        let shot=group_shot(leaves.iter().map(|name|latest.get(*name)));
        // A panel's window of a member is anchored in what that window retains.
        let at_shot=|name:&Arc<str>,shot:&HashSet<EventIdentity>| latest.get(name).filter(|read:&&Read|read.shot_roots()==*shot).cloned().or_else(|| {
            let signal:&Signal=retained.get(name)?;
            let same_shot=|event:&&Arc<Publication>|causal_events(event,true)==*shot;
            let kept=if windowed.contains(name) {signal.history.iter().rev().find(same_shot)} else {signal.recent.as_ref()?.iter().rev().find(same_shot)};
            kept.map(|event|dataset_read(event.clone()))
        });
        let mut joined=HashMap::new();let mut coherent=shot.is_some();
        for name in shot.as_ref().map_or(&[][..],|_|&leaves[..]) {
            let Some(ancestors)=at_shot(name,shot.as_ref().unwrap()).and_then(|read|ancestry(read.anchor())) else {coherent=false;break;};
            for (name,ancestor) in ancestors {
                if joined.get(&name).is_some_and(|old:&Read|old.key()!=ancestor.key()) {coherent=false;break;}
                joined.insert(name,ancestor);
            }
            if !coherent {break;}
        }
        // A member beside the leaves' lineage at that shot (an ancestor's sibling) is read at it too.
        if let Some(shot)=shot.as_ref().filter(|_|coherent) {
            for name in &required {
                if !joined.contains_key(name) { if let Some(read)=at_shot(name,shot) {joined.insert(name.clone(),read);} }
            }
        }
        // Every member at that shot. Its run may be one its signal has replaced since: the
        // group's newest complete shot is still the previous run's while a member has no
        // result of the new one.
        coherent &= required.iter().all(|name|joined.contains_key(name));
        // A board never goes back to an older shot of a source than it showed, nor to an
        // earlier run of it (a panel never regresses): a group behind it -- a member that
        // joined late, a processor replaying its source's run or still at the one before --
        // keeps what it showed until it has caught up. What is made of other signals than it
        // was (a region begun anew on another signal) is another thing, and no older one.
        coherent=coherent && !required.iter().any(|name|previous.selected.get(name).is_some_and(|shown|goes_back(shown,&joined[name])));
        // No newer complete shot: each member keeps what it showed (v2 previous_front), of
        // whichever runs and shots: they stood apart until a consumer came to owe this group.
        // A member that never had a result has none to keep; one whose signal left the
        // Runtime has left the group.
        if !coherent {
            joined=previous.selected.iter().filter(|(name,_)|component.contains(*name) && state.signals.contains_key(*name))
                .map(|(name,read)|(name.clone(),read.clone())).collect();
        }
        for name in component {selected.remove(&name);if let Some(read)=joined.remove(&name) {selected.insert(name,read);}}
    }
    // Keeping an unrelated, undisplayed signal here would create retention
    // without a consumer. Each chosen Read already pins its causal closure.
    selected.retain(|name,_|requested.contains(name));
    selected
}
struct Run {
    token: Generation, record: Arc<RunRecord>, sealed: bool, revision: u64,
    signals: HashMap<Arc<str>, Signal>, outcome: Option<Arc<Value>>,
    subscribers: Arc<[u64]>,
    /// Of a derived run (`begin_derived`), the publication of its source it answered last: with what it committed, or
    /// with nothing (`Runtime::answered`).
    answered: Option<PublicationKey>,
    /// Its owner makes something else of its source now (`Runtime::outdated`).
    outdated: bool,
    /// A run of what it publishes was started after it and is over, with nothing published (`Runtime::starting`).
    passed_over: bool,
}
impl Run {
    fn source(&self) -> Option<&DerivedSource> { self.token.source.as_deref() }
    /// It is of what was owed as somebody asked: begun after the last start there was, and of no acquisition before the newest.
    fn follows(&self, then: &Moment) -> bool { self.record.begun > then.started && self.record.acquired >= then.acquired }
    /// It is over, and has published nothing of a signal it declared.
    fn came_to_nothing(&self, signal: &str) -> bool { self.sealed && self.signals[signal].latest.is_none() }
    /// What stands of a signal it declared, by itself.
    fn standing(&self, signal: &str) -> Standing {
        if self.sealed { Standing::Settled } else if self.signals[signal].latest.is_none() { Standing::Owed } else { Standing::Open }
    }
}
/// When a run made of this run of its source was acquired. That one may have been replaced since: whoever still reads
/// it knows. One nobody reads is older than any that stands.
fn acquired_with(state: &State, source: GenerationId) -> u64 {
    state.runs.get(&source).map(|run| run.record.acquired)
        .or_else(|| state.subscribers.values().find(|subscriber| subscriber.generation == source).map(|subscriber| subscriber.acquired))
        .unwrap_or(0)
}
/// Whether there is more to come of what stands of a signal ([`Runtime::standing`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Standing {
    /// It is of the newest run of it, which goes on.
    Open,
    /// It is of the newest run of it, and that of another signal which is over: its last is still being made.
    Closing,
    /// What stands is of before: a newer run of it was started and has published nothing yet, or it is made of another
    /// signal, of a newer run of which nothing is made yet, or whose maker makes it otherwise now.
    Owed,
    /// It is the last of it until something is started.
    Settled,
}
impl Standing {
    /// Whether there was more of it already than what stands: it is being made, or is to be.
    fn lacks(self) -> bool { matches!(self, Self::Closing | Self::Owed) }
}
/// Why what stands of a signal is not of the last run, or may not be ([`Runtime::stale`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Stale {
    /// The last run of this signal, itself or one it is of, is over with nothing of it published.
    Unpublished(Arc<str>),
    /// `signal`, itself or one it is of, was made of a run of `source` before the last, and nobody makes it anew.
    Left { signal: Arc<str>, source: Arc<str> },
    /// There is nothing of `source` to make `signal`, itself or one it is of, anew of: no longer, or not yet of one that its
    /// maker was given since. What was made before, of whatever it was, stands.
    Sourceless { signal: Arc<str>, source: Arc<str> },
}
/// What whoever asks of what is to come knows of it, and the Runtime does not.
#[derive(Clone, Copy, Default)]
pub struct Outlook<'a> {
    /// What runs that were asked for, and wait to be started (`Runtime::starting`), are to publish.
    pub asked: &'a [Arc<str>],
    /// What panels make as they draw, each with the signal its panel shows: it is that of which one never made comes.
    pub made: &'a [(Arc<str>, Arc<str>)],
    /// Signals nothing more comes of though it is to be made: who makes it is held up. Each with why.
    pub held: &'a [(Arc<str>, String)],
}
/// How far who has seen a signal up to something is with what there was of it as it asked ([`Runtime::reach`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reach {
    /// It has seen all that stood, or was owed, or something later.
    All,
    /// It has not, and there is more, or more comes.
    Behind,
    /// What was owed came to nothing: what stands, if anything does, is of before.
    Nothing,
}
/// What somebody has seen of a signal: which publication, and when that was acquired (`RunRecord::acquired`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Seen { pub key: PublicationKey, acquired: u64 }
/// What there was of a signal as somebody asked for it ([`Runtime::moment`]); by default there was nothing.
#[derive(Clone, Debug, Default)]
pub struct Moment {
    /// What stood of it, where it lacked nothing: who has seen that has seen all there was.
    stood: Option<PublicationKey>,
    /// The newest acquisition that it, or what it is made of, was of.
    acquired: u64,
    /// The last start it had yet to follow: of a run that is to publish it or what it is made of, or that did the latter.
    started: u64,
}
/// The run that holds a signal's name.
fn holds<'a>(state: &'a State, signal: &str) -> Option<&'a Run> { state.signals.get(signal).and_then(|id| state.runs.get(id)) }
/// Who makes a signal of another, run for run, for as long as that goes on: a panel's derivation of it (`begin_derived`),
/// or whoever a follower of that one hands its runs to (`Follower::makes`), by the order given last.
enum Maker<'a> { Derived(&'a Run, &'a DerivedSource), Follower(u64, &'a Following) }
impl<'a> Maker<'a> {
    fn of(state: &'a State, signal: &str) -> Option<Self> {
        if let Some((run, source)) = holds(state, signal).and_then(|run| Some((run, run.source().filter(|source| source.guarded)?))) { return Some(Self::Derived(run, source)); }
        state.followers.iter().filter(|(_, following)| following.makes.iter().any(|name| **name == *signal)).max_by_key(|(ticket, _)| **ticket)
            .map(|(ticket, following)| Self::Follower(*ticket, following))
    }
    fn source(&self) -> &'a Arc<str> { match self { Self::Derived(_, source) => &source.signal, Self::Follower(_, following) => &following.signal } }
}
/// A signal, the one `of` says it is of, and so on to one that is of none. Of signals that came to be made of each other,
/// by a panel between them given another, each once.
fn along<'a>(signal: &'a str, of: impl Fn(&'a str) -> Option<&'a Arc<str>>) -> impl Iterator<Item=&'a str> {
    let mut passed = HashSet::new();
    std::iter::successors(Some(signal), move |signal| Some(&**of(signal)?)).take_while(move |signal| passed.insert(*signal))
}
/// A signal, and by who makes them anew, what it is made of; of one never made its panel says it (`Outlook::made`).
fn made_of<'a>(state: &'a State, signal: &'a str, made: &'a [(Arc<str>, Arc<str>)]) -> impl Iterator<Item=&'a str> {
    along(signal, move |signal| Maker::of(state, signal).map(|maker| maker.source()).or_else(|| unmade(state, signal, made)))
}
/// What the panel shows that is yet to make `signal` for the first time.
fn unmade<'a>(state: &State, signal: &str, made: &'a [(Arc<str>, Arc<str>)]) -> Option<&'a Arc<str>> {
    made.iter().find(|(of, _)| **of == *signal).filter(|_| holds(state, signal).is_none()).map(|(_, shows)| shows)
}
/// What a signal is of, and, where nobody makes it anew, the one run of that it stays of (a processor at rest).
fn is_of<'a>(state: &'a State, signal: &str) -> Option<(&'a Arc<str>, Option<GenerationId>)> {
    if let Some(maker) = Maker::of(state, signal) { return Some((maker.source(), None)); }
    let of = holds(state, signal)?.source()?;
    Some((&of.signal, Some(of.generation?)))
}
/// [`Runtime::standing`], from the signal that is made of none on. A run that ended with nothing published replaces
/// nothing that was derived of the one before.
fn standing(state: &State, signal: &str, outlook: Outlook) -> Standing {
    let chain: Vec<&str> = made_of(state, signal, outlook.made).collect();
    chain.into_iter().rev().fold(Standing::Settled, |source, signal| {
        if outlook.held.iter().any(|(of, _)| **of == *signal) { Standing::Settled }
            else if outlook.asked.iter().any(|of| **of == *signal) { Standing::Owed }
            else { stands(state, signal, source) }
    })
}
/// What stands of `signal`, `source` being how the one it is made of stands.
fn stands(state: &State, signal: &str, source: Standing) -> Standing {
    if state.starting.values().any(|signals| signals.iter().any(|name| **name == *signal)) { return Standing::Owed; }
    let own = |run: Option<&Run>| run.map_or(Standing::Settled, |run| run.standing(signal));
    let Some(maker) = Maker::of(state, signal) else { return if source == Standing::Settled { own(holds(state, signal)) } else { Standing::Owed } };
    if source == Standing::Owed { return Standing::Owed; }
    let run = match maker {
        Maker::Derived(run, of) => {
            let of_it = holds(state, &of.signal).is_none_or(|now| Some(now.token.id) == of.generation || now.signals[&of.signal].latest.is_none());
            if run.outdated || !of_it { return Standing::Owed; }
            Some(run)
        }
        // What is made of the newest run of the source it has yet to go through; or it has gone through them all.
        Maker::Follower(ticket, following) => match following.runs().last().and_then(|ticket| state.subscribers.get(ticket)).map(|run| run.generation) {
            None => holds(state, signal),
            Some(newest) => match state.runs.values().find(|run| run.source().is_some_and(|of| of.follower == Some(ticket) && of.generation == Some(newest))) {
                None => return Standing::Owed,
                Some(run) => Some(run).filter(|run| run.signals.contains_key(signal)).or(holds(state, signal)),
            }
        }
    };
    match own(run) { Standing::Open if source != Standing::Open => Standing::Closing, stands => stands }
}
/// The signal a run's commits derive from (v2 `source_name`): one run of it
/// (`generation`), or the signal across its runs. A guarded route is a derived
/// owner's: it ends with that source run (`end_with_source`), and leaves with the signal.
struct DerivedSource {
    signal: Arc<str>, generation: Option<GenerationId>, guarded: bool,
    /// The follower of the signal whose runs it is made of, when that is told.
    follower: Option<u64>,
}
impl DerivedSource {
    /// Whether what it makes is ever shown at its source's shot. A derived run of no follower is not: it is made of
    /// the picture shown (a fit).
    fn grouped(&self) -> bool {!self.guarded || self.follower.is_some()}
    fn following<'a>(&self,state:&'a State) -> Option<&'a Following> {state.followers.get(&self.follower?)}
    /// How much it has yet to finish, and by which policy it takes it: of the one run of its
    /// source it is of, which it may still read when its follower takes no other, or of all its
    /// follower has -- its source starting again changes nothing of what its group is. None when
    /// nobody says so (any more).
    fn owed(&self,state:&State) -> Option<(DeliveryPolicy,usize)> {
        let follower=self.follower?;
        let Some(of)=self.generation else {
            let following=self.following(state)?;
            return Some((following.policy,following.runs().filter_map(|ticket|state.subscribers.get(ticket)).map(Subscriber::owed).sum()));
        };
        state.subscribers.values().find(|run|run.follower==Some(follower) && run.generation==of).map(|run|(run.policy,run.owed()))
    }
}

/// Whether a run is a member of its source's same-shot group (`coherent_front`): it has answered
/// the source's newest shot, or somebody is to, and the two are then shown together. While it
/// consumes its source that is the run itself, as far as it keeps up. Once it has ended -- and
/// for what a panel derives, at the pace of the display, all along -- it is the follower it was
/// made for, while that has a run of the source in hand or waiting: a picture and its judgement
/// go from one run of the source to the next together, and nothing waits for a follower that is
/// gone.
fn joins_its_source(state:&State,run:&Run,source:&DerivedSource) -> bool {
    if !source.grouped() {return false;}
    if !run.sealed && !source.guarded {return owes_its_group(state,run,source);}
    source.following(state).is_some_and(|following|following.runs().next().is_some()) || answered_newest(state,run,&source.signal)
}

/// Whether a consumer's group waits for it. A consumer with work for the newest source
/// event alone is about to answer it: its group waits, and they are shown together.
/// With nothing to do it is either caught up -- what it last committed answers the
/// source's newest event, so it stays a member and its own consumers' shot still holds
/// the source -- or it owes no shot (it answered the last with nothing, as a group of
/// repeats does until it closes). With more it is catching up. Then its source goes on
/// showing its newest, and the consumer what it has answered. A consumer that takes only
/// the newest is never behind. One that does not say what it reads, or reads no more, keeps
/// its group until it ends.
fn owes_its_group(state:&State,run:&Run,source:&DerivedSource) -> bool {
    match source.owed(state) {
        None => true,
        Some((_,0)) => answered_newest(state,run,&source.signal),
        Some((DeliveryPolicy::Latest,_)) => true,
        Some((_,owed)) => owed==1,
    }
}

/// Whether a run's latest commits answer the newest event of the signal it derives from.
fn answered_newest(state:&State,run:&Run,signal:&Arc<str>) -> bool {
    let Some(newest)=state.signals.get(signal).and_then(|generation|state.runs.get(generation))
        .and_then(|source|source.signals.get(signal)).and_then(|signal|signal.latest.as_ref()) else {return false};
    run.signals.values().filter_map(|signal|signal.latest.as_ref())
        .any(|event|event.event.parents.iter().any(|parent|parent.key==newest.key))
}
/// A standing order for one signal (`Runtime::follow`): each run of it is subscribed for it,
/// under the lock that run begins in.
struct Following {
    signal: Arc<str>, bundle: bool, mode: ReadMode, policy: DeliveryPolicy,
    /// The subscriptions of the runs that began and wait for their turn, oldest first, and
    /// the one handed over last.
    waiting: VecDeque<u64>, taken: Option<u64>,
    /// Shared with those subscriptions, as `interrupted` is: one consumer waits for the next
    /// run or on the run it took.
    changed: Arc<Condvar>, interrupted: bool,
    /// The first acquisition whose runs it takes (`RunRecord::acquired`): a processor may still be at one before it.
    since: u64,
    /// What is made of each run it hands over (`Follower::makes`).
    makes: Vec<Arc<str>>,
}
impl Following {
    /// The subscriptions of the runs it has yet to go through, the one in hand first.
    fn runs(&self) -> impl Iterator<Item=&u64> {self.taken.iter().chain(&self.waiting)}
}
struct Subscriber {
    /// The run it reads, and when that was acquired (`RunRecord::acquired`).
    generation: GenerationId, acquired: u64,
    /// Whose standing order it serves, when it was not asked for this one run alone.
    follower: Option<u64>,
    requests: Vec<ReadRequest>, policy: DeliveryPolicy,
    /// What it reads are whole datasets, each in place of the one before (`Storage::Snapshot`).
    whole: bool,
    queue: VecDeque<Arc<Delivery>>, bytes: u128, terminal: Option<RuntimeError>,
    blocks: HashMap<usize, (Arc<DataBlock>, usize)>,
    /// A Follow queue's first event's payload, which sizes its byte bound.
    first: Option<u128>,
    /// A finite run's committed events, delivered before the queue; its store holds them.
    replay: VecDeque<Arc<Delivery>>,
    changed: Arc<Condvar>,
    /// A delivery taken by `next` and not finished: the next `next` says it is.
    in_hand: bool,
}
impl Subscriber {
    fn new(run: &Run, follower: Option<u64>, requests: Vec<ReadRequest>, policy: DeliveryPolicy, changed: Arc<Condvar>) -> Self {
        let whole = requests.iter().all(|request| run.signals.get(&request.signal).is_some_and(|signal| signal.storage() == Storage::Snapshot));
        Self { generation: run.token.id, acquired: run.record.acquired, follower, requests, policy, whole, queue: VecDeque::new(), bytes: 0, terminal: None,
            blocks: HashMap::new(), first: None, replay: VecDeque::new(), changed, in_hand: false }
    }

    /// Of what waits the newest is all it is to take: it asked for no more, or there is no more.
    fn takes_newest(&self) -> bool { self.whole || matches!(self.policy, DeliveryPolicy::Latest) }

    /// The events it has not finished: the one in hand and those behind it.
    fn owed(&self) -> usize { usize::from(self.in_hand) + self.replay.len() + self.queue.len() }

    fn take(&mut self) -> Option<Arc<Delivery>> {
        let delivery = self.replay.pop_front().or_else(|| {
            let delivery = self.queue.pop_front()?;
            self.account(&delivery, false);
            Some(delivery)
        })?;
        self.in_hand = true;
        Some(delivery)
    }

    /// Its run ended or left: what it has queued is still taken, then this says so.
    fn end(&mut self, why: RuntimeError) {
        self.terminal.get_or_insert(why);
        self.changed.notify_all();
    }

    /// The blocks an event pins itself: its own, or a Snapshot replacement's
    /// independent ones. A finite event's run prefix is its store's, not the queue's.
    fn account_publication(&mut self, publication: &Publication, add: bool) {
        match (&publication.data, &publication.canonical) {
            (Some(data), _) => self.account_data(data, add),
            (None, Some(dataset)) if publication.storage == Storage::Snapshot =>
                for part in dataset.segments() {self.account_data(part.data(),add);},
            _ => {}
        }
    }

    fn account_data(&mut self,data:&Arc<DataBlock>,add:bool) {
        let identity = Arc::as_ptr(data) as usize;
        if add {
            let held = self.blocks.entry(identity).or_insert_with(|| (data.clone(), 0));
            if held.1 == 0 { self.bytes += data.payload_bytes() as u128; }
            held.1 += 1;
        } else {
            let held = self.blocks.get_mut(&identity).unwrap();
            held.1 -= 1;
            if held.1 == 0 {
                self.bytes -= data.payload_bytes() as u128;
                self.blocks.remove(&identity);
            }
        }
    }

    fn account(&mut self, delivery: &Delivery, add: bool) {
        if self.takes_newest() { return; }
        for read in delivery.reads.iter() {
            match read.kind() {
                ReadKind::Event(event) | ReadKind::Canonical(event) => self.account_publication(event, add),
                ReadKind::Window(window) => for event in window.entries.iter() { self.account_publication(event, add); },
            }
            if let Some(lineage)=&read._lineage {
                for event in lineage.publications.values() {self.account_publication(event,add);}
            }
        }
    }

    fn clear_queue(&mut self, garbage: &mut Vec<Arc<Delivery>>) {
        garbage.extend(self.replay.drain(..).chain(self.queue.drain(..)));
        self.blocks.clear(); self.bytes = 0;
    }

    /// Let go of what waits and is said again by what came after it, signal by signal: a run may commit
    /// its signals apart.
    fn keep_newest(&mut self, garbage: &mut Vec<Arc<Delivery>>) {
        let mut said = HashSet::new();
        for waiting in [&mut self.queue, &mut self.replay] {
            let mut kept = VecDeque::new();
            while let Some(delivery) = waiting.pop_back() {
                let anew = delivery.publications.iter().fold(false, |anew, publication| said.insert(publication.key.signal.clone()) || anew);
                if anew { kept.push_front(delivery); } else { garbage.push(delivery); }
            }
            *waiting = kept;
        }
    }

    /// `ahead`: the events and bytes its follower's earlier runs hold, waiting for their turn
    /// too (`ahead_of`): what waits shares one bound.
    fn enqueue(&mut self, delivery: Arc<Delivery>, ahead: (usize, u128), garbage: &mut Vec<Arc<Delivery>>) -> Result<()> {
        let before = self.bytes;
        self.account(&delivery, true);
        self.first.get_or_insert(self.bytes - before);
        self.queue.push_back(delivery);
        let bound = match self.policy {
            _ if self.takes_newest() => { self.keep_newest(garbage); None }
            DeliveryPolicy::Latest => None,
            DeliveryPolicy::Exact { max_events, max_referenced_bytes } => Some((max_events, max_referenced_bytes as u128)),
            DeliveryPolicy::Follow => Some((FOLLOW_EVENTS, FOLLOW_BYTES.max(FOLLOW_FIRST_EVENTS * self.first.unwrap_or(0)))),
        };
        if let Some((max_events, max_bytes)) = bound {
            let (events, bytes) = (ahead.0 + self.queue.len(), ahead.1 + self.bytes);
            if events > max_events || bytes > max_bytes {
                let error = RuntimeError::SubscriptionOverflow { events, referenced_bytes: bytes.min(usize::MAX as u128) as usize };
                self.terminal = Some(error.clone());
                self.clear_queue(garbage);
                self.changed.notify_all();
                return Err(error);
            }
        }
        self.changed.notify_all();
        Ok(())
    }

    fn attach(&mut self, run: &mut Run, ticket: u64, start: Start, garbage: &mut Garbage) -> Result<()> {
        for request in &self.requests {
            let signal = run.signals.get(&request.signal).ok_or_else(|| RuntimeError::UnknownSignal(request.signal.to_string()))?;
            if let ReadMode::Window(width) = request.mode { validate_retention(signal,width)?; }
        }
        let mut current = Vec::new();
        let mut replayed = BTreeMap::<u64, Vec<Arc<Publication>>>::new();
        for request in &self.requests {
            let signal = run.signals.get_mut(&request.signal).unwrap();
            if let ReadMode::Window(width) = request.mode {
                signal.demands.insert(ticket,width);
                if signal.history.is_empty() { signal.history.extend(signal.latest.iter().cloned()); }
            }
            if matches!(start,Start::Replay) && request.mode == ReadMode::Event && signal.store.is_some() {
                for event in signal.replay(run.token.id,&request.signal,&run.record) { replayed.entry(event.key.revision).or_default().push(event); }
            } else if !matches!(start,Start::Next) {
                current.extend(signal.latest.iter().cloned());
            }
        }
        let result = (|| {
            for (revision,publications) in replayed {
                let reads = capture_reads(run,&self.requests,&publications)?;
                self.replay.push_back(Arc::new(Delivery {generation:run.token.id,
                    revision:Some(revision),publications:publications.into(),reads}));
            }
            if !current.is_empty() {
                let reads = capture_reads(run,&self.requests,&current)?;
                self.enqueue(Arc::new(Delivery {generation:run.token.id,
                    revision:None,publications:current.into(),reads}),(0,0),&mut garbage.deliveries)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            release_demands(run,&self.requests,ticket,&mut garbage.publications);
            return Err(error);
        }
        if run.sealed { self.end(RuntimeError::Sealed); }
        let mut ids = run.subscribers.to_vec(); ids.push(ticket); run.subscribers = ids.into();
        Ok(())
    }
}

/// What the runs a follower has yet to take hold before the one `ticket` names, which waits
/// behind them: events and bytes. The run it took is bounded alone, as one asked for by itself is.
fn ahead_of(followers: &HashMap<u64, Following>, subscribers: &HashMap<u64, Subscriber>, ticket: u64) -> (usize, u128) {
    let waiting = subscribers.get(&ticket).and_then(|subscriber| followers.get(&subscriber.follower?)).map(|following| &following.waiting);
    let Some((waiting, turn)) = waiting.and_then(|waiting| Some((waiting, waiting.iter().position(|id| *id == ticket)?))) else { return (0, 0) };
    waiting.iter().take(turn).filter_map(|id| subscribers.get(id))
        .fold((0, 0), |(events, bytes), earlier| (events + earlier.queue.len(), bytes + earlier.bytes))
}

/// Subscribe `run` for a follower, before anything else can be committed to it. A run that
/// cannot be read as asked is handed over in its turn too, and says why.
fn admit(state: &mut State, follower: u64, ticket: u64, run: &mut Run, start: Start, garbage: &mut Garbage) -> Result<()> {
    let following = &state.followers[&follower];
    let mut signals: Vec<Arc<str>> = if following.bundle { run.signals.keys().cloned().collect() } else { vec![following.signal.clone()] };
    signals.sort_unstable();
    let requests = signals.into_iter().map(|signal| ReadRequest { signal, mode: following.mode }).collect();
    let mut subscriber = Subscriber::new(run, Some(follower), requests, following.policy, following.changed.clone());
    let attached = subscriber.attach(run, ticket, start, garbage);
    if let Err(error) = &attached { subscriber.terminal = Some(error.clone()); }
    // Where only the newest is taken, what is owed of the runs that went by is the last one's last event.
    if subscriber.takes_newest() {
        let last = following.waiting.iter().rev().copied().find(|id| state.subscribers.get(id).is_some_and(|earlier| earlier.owed() > 0));
        let passed: Vec<u64> = following.waiting.iter().copied()
            .filter(|id| Some(*id) != last && state.subscribers.get(id).is_some_and(Subscriber::takes_newest)).collect();
        for id in passed { detach(state, id, garbage); }
    }
    state.subscribers.insert(ticket, subscriber);
    let following = state.followers.get_mut(&follower).expect("the follower admitted for");
    following.waiting.push_back(ticket);
    following.changed.notify_all();
    attached
}

/// Take a subscription away: its run feeds it no more and keeps no history for it.
fn detach(state: &mut State, ticket: u64, garbage: &mut Garbage) {
    let Some(subscriber) = state.subscribers.remove(&ticket) else { return };
    if let Some(run) = state.runs.get_mut(&subscriber.generation) {
        run.subscribers = run.subscribers.iter().copied().filter(|id| *id != ticket).collect();
        release_demands(run, &subscriber.requests, ticket, &mut garbage.publications);
        if subscriber.requests.iter().any(|request| matches!(request.mode, ReadMode::Window(_))) { notify_changes(state); }
    }
    if let Some(following) = subscriber.follower.and_then(|follower| state.followers.get_mut(&follower)) {
        following.waiting.retain(|id| *id != ticket);
        following.taken = following.taken.filter(|id| *id != ticket);
        // What it was to answer, nobody may be now (`joins_its_source`).
        notify_changes(state);
    }
    garbage.subscribers.push(subscriber);
}

fn capture_reads(run: &mut Run, requests: &[ReadRequest], publications: &[Arc<Publication>]) -> Result<Arc<[Read]>> {
    publications.iter().map(|event| {
        let request = requests.iter().find(|request| request.signal == event.key.signal).unwrap();
        match request.mode {
            ReadMode::Event => Ok(Read::from_event(event.clone())),
            ReadMode::Dataset => Ok(dataset_read(event.clone())),
            ReadMode::Window(width) => window_read(run.signals.get_mut(&request.signal).unwrap(),width).map(Read::from_window),
        }
    }).collect()
}

fn release_demands(run: &mut Run, requests: &[ReadRequest], ticket: u64, garbage: &mut Vec<Arc<Publication>>) {
    for request in requests {
        if matches!(request.mode, ReadMode::Window(_)) {
            let signal = run.signals.get_mut(&request.signal).unwrap();
            signal.demands.remove(&ticket);
            if signal.trim(garbage) { signal.view_epoch += 1; }
        }
    }
}
/// What commits release, dropped outside the state lock.
#[derive(Default)]
struct Garbage { publications: Vec<Arc<Publication>>, deliveries: Vec<Arc<Delivery>>, heads: Vec<Arc<PayloadLineage>>, subscribers: Vec<Subscriber> }

/// A run as the journal names it: its owner and the start of its generation's id.
fn journal_run(generation: &Generation) -> (String, String) {
    (generation.owner.to_string(), generation.id.as_uuid().simple().to_string()[..8].to_owned())
}

/// What the Runtime has just published, kept for whoever looks into a fault afterwards: every event's data
/// in the order it was committed, as much as a budget of memory holds and no older than the journal goes
/// back. The oldest goes first, whichever signal it is of, so every signal is kept for the same length of
/// time -- a small result as long as the frames it was made from, and no longer.
#[derive(Default)]
struct Recent {
    budget: usize,
    kept: VecDeque<(u64, Arc<Publication>)>,
    /// The memory `kept` pins: each data block once, however many kept publications share it.
    bytes: usize,
    blocks: HashMap<usize, (usize, usize)>,
}

impl Recent {
    fn block(publication: &Publication) -> Option<(usize, usize)> {
        publication.data.as_ref().map(|data| (Arc::as_ptr(data) as usize, data.payload_bytes()))
    }

    fn keep(&mut self, us: u64, publication: &Arc<Publication>, garbage: &mut Vec<Arc<Publication>>) {
        let Some((block, bytes)) = Self::block(publication) else { return };
        let held = self.blocks.entry(block).or_insert((0, bytes));
        if held.0 == 0 { self.bytes += bytes; }
        held.0 += 1;
        self.kept.push_back((us, publication.clone()));
        self.shed(us, garbage);
    }

    /// Let go of what is over the budget or older than the journal keeps, oldest first.
    fn shed(&mut self, now: u64, garbage: &mut Vec<Arc<Publication>>) {
        let oldest = now.saturating_sub(crate::journal::KEPT.as_micros() as u64);
        while self.kept.front().is_some_and(|(us, _)| self.bytes > self.budget || *us < oldest) {
            let (_, publication) = self.kept.pop_front().expect("a front");
            if let Some((block, bytes)) = Self::block(&publication) {
                let gone = self.blocks.get_mut(&block).is_some_and(|held| { held.0 -= 1; held.0 == 0 });
                if gone { self.blocks.remove(&block); self.bytes -= bytes; }
            }
            garbage.push(publication);
        }
    }
}

/// What [`Runtime::recent`] answers: the budget, the memory now pinned, and the kept publications, oldest
/// first, each with when it was committed (microseconds since the Unix epoch).
pub struct RecentData { pub budget: usize, pub bytes: usize, pub publications: Vec<(u64, Arc<Publication>)> }

impl RecentData {
    /// How far back the kept data goes from `now_us`, in seconds; None while nothing is kept.
    pub fn span_seconds(&self, now_us: u64) -> Option<f64> {
        self.publications.first().map(|(us, _)| now_us.saturating_sub(*us) as f64 / 1e6)
    }
}

/// One committed event. Recent data keeps it whole (its data, ordinals, commit time and the events it is
/// of, carried by a diagnostics archive), so the journal says it only when Recent cannot: no recent data
/// kept, or an output without data.
fn commit_locked(state: &mut State, generation: &Generation, bundle: &Bundle, newest: bool, garbage: &mut Garbage) -> Result<Arc<Delivery>> {
    let committed = commit_checked(state, generation, bundle, newest, garbage);
    let mut kept = false;
    if let (Ok(delivery), Some(recent)) = (&committed, state.recent.as_mut()) {
        let now = crate::journal::now_us();
        for publication in delivery.publications.iter() { recent.keep(now, publication, &mut garbage.publications); }
        kept = delivery.publications.iter().all(|publication| publication.data.is_some());
    }
    if committed.is_ok() && !kept {
        crate::journal::note_with("runtime", "commit", || {
            let (owner, run) = journal_run(generation);
            let outputs: serde_json::Map<String, Value> = bundle.inputs.iter().map(|input| (input.signal().to_string(), input.ordinal().into())).collect();
            let parents: Vec<String> = bundle.parents.iter().map(|parent| match parent.key.ordinal {
                Some(ordinal) => format!("{}#{ordinal}", parent.key.signal), None => parent.key.signal.to_string() }).collect();
            serde_json::json!({"owner": owner, "run": run, "out": outputs, "of": parents})
        });
    }
    committed
}

fn commit_checked(state: &mut State, generation: &Generation, bundle: &Bundle, newest: bool, garbage: &mut Garbage) -> Result<Arc<Delivery>> {
    if bundle.inputs.is_empty() { return Err(RuntimeError::EmptyBundle); }
    if !bundle.metadata.is_object() { return Err(RuntimeError::InvalidMetadata); }
    if state.closed { return Err(RuntimeError::Closed); }
    let event = Arc::new(EventRecord { metadata: bundle.metadata.clone(),
        parents: bundle.parents.iter().map(|p| ParentRecord {
            key: p.key.clone(), run: p.run.clone(), event: p.event.clone(),
        }).collect() });
    // Asked before the run itself, which leaves with its source (`leave_with_source`).
    if let Some(source)=generation.source.as_ref().filter(|source|source.guarded) {
        if state.signals.get(&source.signal)!=source.generation.as_ref() {return Err(RuntimeError::SourceSuperseded);}
        if !bundle.parents.first().is_some_and(|parent|Some(parent.key.generation)==source.generation
            && parent.key.signal==source.signal) {
            return Err(RuntimeError::InvalidLayout("Derived bundle anchor does not belong to its declared source".into()));
        }
    }
    let run = state.runs.get_mut(&generation.id).ok_or(RuntimeError::UnknownGeneration)?;
    if run.sealed { return Err(RuntimeError::Sealed); }
    let revision = run.revision.checked_add(1).ok_or(RuntimeError::CounterExhausted)?;
    let mut names = HashSet::new();
    let mut prepared = Vec::with_capacity(bundle.inputs.len());
    // Every sibling is checked before any state or subscriber changes.
    for input in &bundle.inputs {
        let name=input.signal();
        if !names.insert(name.clone()) { return Err(RuntimeError::DuplicateSignal(name.to_string())); }
        let signal = run.signals.get(name).ok_or_else(|| RuntimeError::UnknownSignal(name.to_string()))?;
        let (data, placement, snapshot) = match input {
            Input::Event {data,origin,shot_time,ordinal,..} => {
                if shot_time.is_some_and(|time| !time.is_finite()) {
                    return Err(RuntimeError::InvalidLayout("A shot time must be finite".into()));
                }
                if signal.stamped.is_some_and(|stamped| stamped != shot_time.is_some()) {
                    return Err(RuntimeError::InvalidLayout("A signal stamps every shot with its time or none".into()));
                }
                // A later shot is later in time; a revised one keeps its place.
                if let (Some(time), Some(latest)) = (shot_time, signal.latest.as_ref()) {
                    if latest.key.ordinal.is_some_and(|last| *ordinal > last) && latest.shot_time.is_some_and(|last| *time <= last) {
                        return Err(RuntimeError::OutOfOrder(name.to_string()));
                    }
                }
                match (&signal.store,origin) {
                (None,None) => (Some(admit_block(data,&signal.schema).ok_or_else(|| RuntimeError::SchemaChanged(name.to_string()))?), None,None),
                (Some(store),Some(origin)) => {
                    let extent = [data.schema().domain(DomainRole::Repeat).size(),
                        data.schema().domain(DomainRole::Point).size()];
                    let placement = Placement::new(*origin,extent,data.clone()).map_err(RuntimeError::InvalidLayout)?;
                    store.validate(std::slice::from_ref(&placement)).map_err(RuntimeError::InvalidLayout)?;
                    (Some(data.clone()),Some(placement),None)
                }
                _ => return Err(RuntimeError::InvalidLayout("Only finite outputs require a Repeat/Point placement".into())),
            }},
            Input::Dataset {snapshot,..} => {
                if signal.storage() != Storage::Snapshot {
                    return Err(RuntimeError::InvalidLayout("Complete datasets require a Snapshot declaration".into()));
                }
                (None,None,Some(snapshot.with_schema(signal.schema.clone()).ok()
                    .or_else(|| signal.schema.holds(snapshot.schema()).then(|| snapshot.clone()))
                    .ok_or_else(|| RuntimeError::SchemaChanged(name.to_string()))?))
            }
        };
        if input.ordinal().is_some_and(|ordinal|signal.last_ordinal.is_some_and(|last|last>ordinal)) {
            return Err(RuntimeError::OutOfOrder(name.to_string()));
        }
        prepared.push((input,data,placement,snapshot));
    }
    let mut prepared_publications = Vec::with_capacity(prepared.len());
    for (input,data,placement,snapshot) in prepared {
        let signal = run.signals.get_mut(input.signal()).unwrap();
        // The same lock still protects the prevalidated stores. No
        // fallible sibling installation remains after preflight.
        let canonical = snapshot.or_else(||signal.store.as_mut().zip(placement)
            .map(|(store,placement)|store.commit(vec![placement]).expect("finite store preflight under Runtime lock")));
        if signal.store.is_some() {
            signal.events.push(Arc::new(FiniteEvent {previous:signal.events.last().cloned(),
                revision,ordinal:input.ordinal(),event:event.clone()}));
        }
        let shot_time = match input { Input::Event {shot_time,..} => *shot_time, _ => None };
        if matches!(input, Input::Event {..}) { signal.stamped = Some(shot_time.is_some()); }
        prepared_publications.push(Publication {
            key: PublicationKey { generation: generation.id, signal: input.signal().clone(), revision, ordinal: input.ordinal() },
            data, run: run.record.clone(), event: event.clone(), canonical, shot_time,
            events: signal.events.last().cloned(),
            storage: signal.storage(),
            lineage:Weak::new(),
        });
    }
    // A current head and an in-flight Read own this flattened payload
    // closure. Publications retained in history carry only a Weak
    // link, so forty ROI samples do not pin forty full camera frames.
    let head=Arc::new_cyclic(|weak| {
        let mut closure=HashMap::new();
        if generation.source.as_deref().is_some_and(DerivedSource::grouped) {
            for parent in &bundle.parents {
                if let Some(lineage)=parent.lineage.upgrade() {
                    closure.extend(lineage.publications.iter().map(|(key,value)|(key.clone(),value.clone())));
                }
                closure.insert(parent.key.clone(),parent.clone());
            }
        }
        for mut publication in prepared_publications {
            publication.lineage=weak.clone();
            closure.insert(publication.key.clone(),Arc::new(publication));
        }
        PayloadLineage {publications:closure}
    });
    let publications: Arc<[_]> = bundle.inputs.iter().map(|input|head.publications[&PublicationKey {
        generation:generation.id,signal:input.signal().clone(),revision,ordinal:input.ordinal(),
    }].clone()).collect();
    for publication in publications.iter() {
        let signal = run.signals.get_mut(&publication.key.signal).unwrap();
        if let Some(ordinal)=publication.key.ordinal {signal.last_ordinal=Some(ordinal);}
        if let Some(previous)=signal.head.replace(head.clone()) {garbage.heads.push(previous);}
        if let Some(previous) = signal.latest.replace(publication.clone()) { garbage.publications.push(previous); }
        signal.keep_recent(publication,&mut garbage.publications);
        if signal.capacity() > 0 {
            // Recomputing the same source ordinal revises that sample;
            // it is not an invented extra camera shot.
            if signal.history.back().is_some_and(|p| p.key.ordinal == publication.key.ordinal) {
                garbage.publications.push(signal.history.pop_back().unwrap());
            }
            signal.history.push_back(publication.clone());
        }
        signal.trim(&mut garbage.publications);
        signal.views.clear();
    }
    run.revision = revision;
    let derived = run.source().is_some_and(|source| source.guarded);
    if derived { run.answered = bundle.parents.first().map(|parent| parent.key.clone()); }
    let subscriber_ids = run.subscribers.clone();
    let reads = publications.iter().cloned().map(Read::from_event).collect();
    let committed = Arc::new(Delivery { generation: generation.id, revision: Some(revision), publications, reads });
    let State { runs, subscribers, followers, .. } = &mut *state;
    let run = runs.get_mut(&generation.id).unwrap();
    for ticket in subscriber_ids.iter() {
        let ahead = ahead_of(followers, subscribers, *ticket);
        let Some(subscriber) = subscribers.get_mut(ticket).filter(|s| s.terminal.is_none()) else { continue; };
        if !newest && subscriber.takes_newest() { continue; }
        let publications: Arc<[_]> = committed.publications.iter().filter(|p|
            subscriber.requests.iter().any(|request| request.signal == p.key.signal)).cloned().collect();
        if publications.is_empty() { continue; }
        let result = capture_reads(run,&subscriber.requests,&publications).and_then(|reads|
            subscriber.enqueue(Arc::new(Delivery { generation: generation.id, revision: Some(revision), publications, reads }), ahead, &mut garbage.deliveries));
        if let Err(error) = result {
            subscriber.terminal = Some(error);
            subscriber.clear_queue(&mut garbage.deliveries);
            release_demands(run,&subscriber.requests,*ticket,&mut garbage.publications);
            subscriber.changed.notify_all();
        }
    }
    if derived { end_with_source(state); }
    Ok(committed)
}

struct State {
    /// What is kept of recent publications (`Runtime::keep_recent`); None while nothing is asked to be.
    recent: Option<Recent>,
    runs: HashMap<GenerationId, Run>, owners: HashMap<Arc<str>, GenerationId>,
    signals: HashMap<Arc<str>, GenerationId>, subscribers: HashMap<u64, Subscriber>, followers: HashMap<u64, Following>, next_ticket: u64, closed: bool,
    /// What the runs that were started and have not begun are to publish, by the ticket of each start (`Runtime::starting`).
    starting: HashMap<u64, Vec<Arc<str>>>,
    watches: HashMap<u64, (SyncSender<()>, Arc<AtomicBool>)>,
}
struct Inner { state: Mutex<State> }

#[derive(Clone)]
pub struct Runtime { inner: Arc<Inner> }
impl Default for Runtime { fn default() -> Self { Self::new() } }
impl Runtime {
    pub fn new() -> Self {
        Self { inner: Arc::new(Inner { state: Mutex::new(State {
            recent: None,
            runs: HashMap::new(), owners: HashMap::new(), signals: HashMap::new(),
            subscribers: HashMap::new(), followers: HashMap::new(), next_ticket: 1, closed: false, starting: HashMap::new(), watches: HashMap::new(),
        }) }) }
    }

    pub fn watch_changes(&self) -> Result<ChangeWatch> {
        let mut state = self.inner.state.lock().unwrap();
        if state.closed { return Err(RuntimeError::Closed); }
        let ticket = take_ticket(&mut state)?;
        let (sender, receiver) = mpsc::sync_channel(1);
        let pending = Arc::new(AtomicBool::new(false));
        state.watches.insert(ticket, (sender, pending.clone()));
        Ok(ChangeWatch { inner: Arc::downgrade(&self.inner), ticket, receiver, pending })
    }

    /// A run that is to publish `signals` has been started. It begins when it knows what of (`begin`, `begin_consuming`),
    /// and until then what stands of them is of the run before: owed (`standing`). Let go of once it has begun, or is over
    /// without.
    pub fn starting(&self, signals: impl IntoIterator<Item = Arc<str>>) -> Starting {
        let mut state = self.inner.state.lock().unwrap();
        let ticket = take_ticket(&mut state).unwrap_or(u64::MAX);
        state.starting.insert(ticket, signals.into_iter().collect());
        Starting { inner: Arc::downgrade(&self.inner), ticket }
    }

    pub fn begin(&self, owner: impl Into<Arc<str>>, outputs: Vec<Declaration>, metadata: Value) -> Result<Generation> {
        self.begin_run(owner.into(),outputs,metadata,None,None)
    }

    /// A run that stands for a saved Figure: what it publishes descends from `imported`.
    pub fn begin_imported(&self, owner: impl Into<Arc<str>>, outputs: Vec<Declaration>, metadata: Value, imported: Arc<dyn ImportedRun>) -> Result<Generation> {
        self.begin_run(owner.into(),outputs,metadata,None,Some(imported))
    }

    /// What a panel derives of the read `source`: an actual causal route, not a naming
    /// convention. It is of that one run of the signal: it ends with that, once the last of it is
    /// answered or another run stands in its place, and leaves with the signal. `follower`:
    /// whose runs of the signal it is made of; its source's pictures wait for what is made of
    /// them while that has any (`joins_its_source`). Without one -- a fit, made of the picture
    /// shown -- it holds nothing back.
    pub fn begin_derived(&self, owner: impl Into<Arc<str>>, outputs: Vec<Declaration>, metadata: Value,
                         source:&PublicationKey, follower:Option<FollowerTicket>) -> Result<Generation> {
        self.begin_run(owner.into(),outputs,metadata,Some(DerivedSource {signal:source.signal.clone(),
            generation:Some(source.generation),guarded:true,follower:follower.map(|ticket|ticket.0)}),None)
    }

    /// A plugin run that consumes `source` and commits each result with the
    /// source event it is of: a same-shot route of that signal like a derived
    /// owner (v2 processors and source-reading producers), so a picture and a
    /// judgement of it are selected as one shot whoever else consumes either.
    /// It is of one run of `source` (`generation`), whose remaining queue it keeps
    /// committing when that is replaced, or follows the signal across its runs (None).
    /// `follower`: who hands it its source's runs, one delivery at a time. Its group waits for
    /// it for the shot it owes alone, and, once it has ended, for that follower's next run
    /// (`joins_its_source`).
    pub fn begin_consuming(&self, owner: impl Into<Arc<str>>, outputs: Vec<Declaration>, metadata: Value,
                           source: Arc<str>, generation: Option<GenerationId>, follower: Option<FollowerTicket>) -> Result<Generation> {
        self.begin_run(owner.into(),outputs,metadata,Some(DerivedSource {signal:source,generation,guarded:false,follower:follower.map(|ticket|ticket.0)}),None)
    }

    fn begin_run(&self, owner:Arc<str>, outputs:Vec<Declaration>, metadata:Value,
                 source:Option<DerivedSource>, imported:Option<Arc<dyn ImportedRun>>) -> Result<Generation> {
        if owner.is_empty() || owner.trim() != owner.as_ref() || outputs.is_empty() {
            return Err(RuntimeError::InvalidDeclaration("An owner and at least one output are required".into()));
        }
        if !metadata.is_object() { return Err(RuntimeError::InvalidMetadata); }
        let mut names = HashSet::new();
        for output in &outputs {
            if output.signal.is_empty() || output.signal.trim() != output.signal.as_ref() || !names.insert(output.signal.clone()) {
                return Err(RuntimeError::InvalidDeclaration("Output names must be canonical and unique".into()));
            }
        }
        let token = Generation { id: GenerationId(Uuid::new_v4()), owner: owner.clone(), source: source.map(Arc::new) };
        let source = token.source.as_deref();
        let mut old = Vec::new();
        let mut garbage = Garbage::default();
        {
            let mut state = self.inner.state.lock().unwrap();
            if state.closed { return Err(RuntimeError::Closed); }
            if let Some((signal,generation))=source.filter(|source|source.guarded).and_then(|source|Some((&source.signal,source.generation?))) {
                if state.signals.get(signal)!=Some(&generation) {return Err(RuntimeError::SourceSuperseded);}
                let run=state.runs.get(&generation).ok_or(RuntimeError::SourceSuperseded)?;
                if run.token.owner==owner {return Err(RuntimeError::InvalidDeclaration("A derived owner cannot follow itself".into()));}
            }
            let previous = state.owners.get(&owner).copied();
            if previous.is_some_and(|id| !state.runs[&id].sealed) { return Err(RuntimeError::OwnerRunning); }
            for name in &names {
                if state.signals.get(name).is_some_and(|id| Some(*id) != previous) {
                    return Err(RuntimeError::SignalOwned(name.to_string()));
                }
            }
            let begun = take_ticket(&mut state)?;
            let acquired = source.and_then(|source| source.generation).map_or(begun, |source| acquired_with(&state, source));
            let followers: Vec<u64> = state.followers.iter()
                .filter(|(_, following)| names.contains(&following.signal) && acquired >= following.since).map(|(id, _)| *id).collect();
            let followers = followers.into_iter().map(|follower| Ok((follower, take_ticket(&mut state)?))).collect::<Result<Vec<_>>>()?;
            old.extend(previous.and_then(|id| remove_run(&mut state, id)));
            let signals = outputs.into_iter().map(|output| {
                // Axis identity belongs to the logical signal, not to a run.
                // A deterministic namespace needs no forever-growing registry.
                let history_axis: Arc<str> = format!("history.{}", Uuid::new_v5(
                    &Uuid::NAMESPACE_URL, format!("zlc:history:{}",output.signal).as_bytes())).into();
                let time_axis: Arc<str> = format!("{history_axis}.time").into();
                state.signals.insert(output.signal.clone(), token.id);
                let store = matches!(output.storage,Storage::Finite).then(|| DatasetStore::new(output.schema.clone()));
                (output.signal, Signal { schema: output.schema, latest: None, last_ordinal:None, head:None, history: VecDeque::new(),
                    demands: BTreeMap::new(), recent: source.filter(|source|source.grouped()).map(|_|VecDeque::new()), views: HashMap::new(), view_epoch: 0,
                    window_schemas: HashMap::new(), history_axis, time_axis, stamped: None, store,
                    history_capable: matches!(output.storage,Storage::Latest), events: Vec::new() })
            }).collect();
            state.owners.insert(owner.clone(), token.id);
            let mut run = Run { token: token.clone(), sealed: false, revision: 0, signals,
                record: Arc::new(RunRecord { generation: token.id, owner:owner.clone(), metadata, begun, acquired, source: token.source.clone(), imported }),
                outcome: None, subscribers: Arc::from([]),answered:None,outdated:false,passed_over:false };
            // Whoever follows a signal of it has its subscription, and what that retains,
            // before the producer can commit the first event: nobody races the run's start.
            for (follower,ticket) in followers { let _=admit(&mut state,follower,ticket,&mut run,Start::Next,&mut garbage); }
            crate::journal::note_with("runtime", "begin", || {
                let (owner, id) = journal_run(&token);
                let mut signals: Vec<&str> = run.signals.keys().map(|name| &**name).collect();
                signals.sort_unstable();
                serde_json::json!({"owner": owner, "run": id, "signals": signals,
                    "source": source.map(|source| source.signal.to_string())})
            });
            state.runs.insert(token.id,run);
            leave_with_source(&mut state,&mut old);
            end_with_source(&mut state);
            notify_changes(&state);
        }
        drop((old,garbage)); // Large buffers are released outside the state lock.
        Ok(token)
    }

    pub fn commit(&self, generation: &Generation, bundle: &Bundle) -> Result<Arc<Delivery>> {
        let mut garbage = Garbage::default();
        let result = {
            let mut state = self.inner.state.lock().unwrap();
            let committed = commit_locked(&mut state, generation, bundle, true, &mut garbage);
            if committed.is_ok() { notify_changes(&state); }
            committed
        };
        drop(garbage); // Large buffers are released outside the state lock.
        result
    }

    /// Commit consecutive event bundles under one lock, each its own event in order
    /// as `commit` would make it: every Exact and Follow subscriber takes each, a
    /// Latest subscriber the newest, and the change watch one wake. Answers the last delivery.
    pub fn commit_events(&self, generation: &Generation, bundles: &[Bundle]) -> Result<Arc<Delivery>> {
        let count = bundles.len();
        if count == 0 { return Err(RuntimeError::EmptyBundle); }
        let mut garbage = Garbage::default();
        let (mut last, mut failed) = (None, None);
        {
            let mut state = self.inner.state.lock().unwrap();
            for (index, bundle) in bundles.iter().enumerate() {
                match commit_locked(&mut state, generation, bundle, index + 1 == count, &mut garbage) {
                    Ok(delivery) => last = Some(delivery),
                    Err(error) => { failed = Some(error); break; }
                }
            }
            if last.is_some() { notify_changes(&state); }
        }
        drop(garbage);
        match failed { Some(error) => Err(error), None => Ok(last.unwrap()) }
    }

    pub fn read_latest(&self, generation: &Generation, signal: &str) -> Result<Arc<Publication>> {
        let state = self.inner.state.lock().unwrap();
        signal_ref(&state, generation.id, signal)?.latest.clone().ok_or(RuntimeError::NoData)
    }

    /// The newest publication of `signal`, of the run that holds the name now.
    pub fn newest(&self, signal: &str) -> Option<PublicationKey> { newest(&self.inner.state.lock().unwrap(), signal).cloned() }

    pub fn schema(&self, generation: &Generation, signal: &str) -> Result<Arc<DatasetSchema>> {
        let state = self.inner.state.lock().unwrap();
        Ok(signal_ref(&state,generation.id,signal)?.schema.clone())
    }

    pub fn signals(&self) -> Vec<SignalDescription> {
        let state = self.inner.state.lock().unwrap();
        let mut descriptions: Vec<_> = state.runs.values().flat_map(|run| run.signals.iter().map(|(name,signal)| SignalDescription {
            generation:run.token.clone(),signal:name.clone(),schema:signal.schema.clone(),finite:signal.store.is_some(),
            published:signal.latest.is_some(),sealed:run.sealed,
            history_capable:signal.history_capable,history_capacity:signal.capacity(),retained_events:signal.history.len(),
        })).collect();
        descriptions.sort_unstable_by(|left,right|left.signal.cmp(&right.signal));
        descriptions
    }

    /// Nothing came of `publication`, a read of its source, for a derived run: that is answered all the same, and the run
    /// ends with its source if it was the last.
    pub fn answered(&self, generation: &Generation, publication: &PublicationKey) -> Result<()> {
        let mut state = self.inner.state.lock().unwrap();
        let run = state.runs.get_mut(&generation.id).ok_or(RuntimeError::UnknownGeneration)?;
        if !run.source().is_some_and(|source| source.guarded && source.generation == Some(publication.generation) && source.signal == publication.signal) {
            return Err(RuntimeError::InvalidLayout("A derived run answers its declared source alone".into()));
        }
        run.answered = Some(publication.clone());
        end_with_source(&mut state);
        Ok(())
    }

    /// The owner of a derived run makes something else of its source now, and could not yet: what it made before stands
    /// until it has the next, and is what nobody asks for.
    pub fn outdated(&self, generation: &Generation) -> Result<()> {
        self.inner.state.lock().unwrap().runs.get_mut(&generation.id).ok_or(RuntimeError::UnknownGeneration)?.outdated = true;
        Ok(())
    }

    /// Whether there is more to come of what stands of a signal, from the start of a run of it on (`starting`). What is
    /// made of another one, run for run, is made again of every run of that: it stands as that does until it is of the last
    /// of it.
    pub fn standing(&self, signal: &str) -> Standing { self.standing_while(signal, Outlook::default()) }

    /// `standing`, with what the asker knows of what is to come.
    pub fn standing_while(&self, signal: &str, outlook: Outlook) -> Standing { standing(&self.inner.state.lock().unwrap(), signal, outlook) }

    /// What `signal` is made of, itself first, that is made anew only as its panel draws: of the picture (a fit), what
    /// nobody takes the runs of its source for any more (a region, from when they are laid out otherwise until it is drawn),
    /// or what was never made (`Outlook::made`).
    pub fn drawn(&self, signal: &str, made: &[(Arc<str>, Arc<str>)]) -> Vec<Arc<str>> {
        let state = self.inner.state.lock().unwrap();
        made_of(&state, signal, made).filter(|signal| match Maker::of(&state, signal) {
            Some(Maker::Derived(_, of)) => of.following(&state).is_none(),
            Some(Maker::Follower(..)) => false,
            None => unmade(&state, signal, made).is_some(),
        }).map(Into::into).collect()
    }

    /// Which signal it is that `signal` lacks something for (`Standing::Owed`, `Standing::Closing`), itself or one it is
    /// made of, and what that one is made of; a run of its own is made of none.
    pub fn awaited(&self, signal: &str) -> Option<(Arc<str>, Option<Arc<str>>)> {
        let state = self.inner.state.lock().unwrap();
        let of = made_of(&state, signal, &[]).take_while(|signal| standing(&state, signal, Outlook::default()).lacks()).last()?;
        Some((of.into(), Maker::of(&state, of).map(|maker| maker.source().clone())))
    }

    /// Why what stands of `signal` is not of the last run, or may not be, by the nearest of those it is of. None: it is, or
    /// who makes it is to have it so (`standing`).
    pub fn stale(&self, signal: &str) -> Option<Stale> {
        let state = self.inner.state.lock().unwrap();
        let stands = |signal| Some((signal, holds(&state, signal)?));
        along(signal, |signal| Some(is_of(&state, signal)?.0)).map_while(stands).find_map(|(signal, run)| {
            if run.passed_over || run.came_to_nothing(signal) { return Some(Stale::Unpublished(signal.into())); }
            let (source, of) = is_of(&state, signal)?;
            let (now, owed) = (holds(&state, source), standing(&state, source, Outlook::default()) == Standing::Owed);
            if now.is_none() && !owed { return Some(Stale::Sourceless { signal: signal.into(), source: source.clone() }); }
            let other = owed || now.is_some_and(|now| Some(now.token.id) != of && !now.came_to_nothing(source));
            (of.is_some() && other).then(|| Stale::Left { signal: signal.into(), source: source.clone() })
        })
    }

    /// What there is of a signal, for who asks for it now (`reach`).
    pub fn moment(&self, signal: &str) -> Moment { self.moment_while(signal, Outlook::default()) }

    /// `moment`, with what the asker knows of what is to come. What is held up is owed all the same.
    pub fn moment_while(&self, signal: &str, outlook: Outlook) -> Moment {
        let (state, outlook) = (self.inner.state.lock().unwrap(), Outlook { held: &[], ..outlook });
        let of: Vec<&str> = made_of(&state, signal, outlook.made).collect();
        let runs: Vec<(usize, &RunRecord)> = of.iter().enumerate().filter_map(|(step, signal)| Some((step, &*holds(&state, signal)?.record))).collect();
        let starting = |signal: &str| state.starting.iter().filter(|(_, signals)| signals.iter().any(|name| **name == *signal)).map(|(ticket, _)| *ticket)
            // One yet to be started begins after every number given so far.
            .chain(outlook.asked.iter().any(|name| **name == *signal).then(|| state.next_ticket - 1)).max().unwrap_or(0);
        Moment {
            stood: newest(&state, signal).filter(|_| !standing(&state, signal, outlook).lacks()).cloned(),
            // An acquisition counts from its start on: what is made of the one before meanwhile is no newer than that.
            acquired: runs.iter().map(|(step, run)| run.acquired.max(if run.acquired == run.begun { starting(of[*step]) } else { 0 })).max().unwrap_or(0),
            started: runs.iter().filter(|(step, _)| *step > 0).map(|(_, run)| run.begun).chain(of.iter().map(|signal| starting(signal))).max().unwrap_or(0),
        }
    }

    /// Whether who has seen a signal up to `seen` lacks something of what there was as it asked, and that is there or
    /// comes (`Reach::Behind`).
    pub fn behind(&self, signal: &str, seen: Option<&Seen>, then: &Moment) -> bool { self.reach(signal, seen, then, Outlook::default()) == Reach::Behind }

    /// How far who has seen a signal up to `seen` is with what there was of it as it asked (`then`): what stood of it, and
    /// what was owed. What has been started since it need not wait for.
    pub fn reach(&self, signal: &str, seen: Option<&Seen>, then: &Moment, outlook: Outlook) -> Reach {
        let has = |key: &PublicationKey| seen.is_some_and(|seen| seen.key.generation == key.generation && seen.key.revision >= key.revision);
        if seen.is_some_and(|seen| seen.acquired > then.acquired) || then.stood.as_ref().is_some_and(has) { return Reach::All; }
        let state = self.inner.state.lock().unwrap();
        let standing = standing(&state, signal, outlook);
        let Some((run, last)) = holds(&state, signal).and_then(|run| Some((run, &run.signals.get(signal)?.latest.as_ref()?.key))) else {
            return if standing == Standing::Owed { Reach::Behind } else { Reach::Nothing };
        };
        let more = match standing {
            // It may lack what was started since: its run was of all there was, and is over.
            Standing::Closing | Standing::Owed => !(run.sealed && !run.outdated && run.follows(then) && has(last)),
            // Of a run that goes on, anything; of the one that stood, what stood.
            Standing::Open => seen.is_none_or(|seen| seen.key.generation != last.generation) || then.stood.as_ref().is_some_and(|stood| stood.generation == last.generation),
            Standing::Settled => !has(last),
        };
        if more { Reach::Behind } else if run.follows(then) { Reach::All } else { Reach::Nothing }
    }

    /// What who goes through the whole of `run`, a run of `signal`, has seen of it.
    pub fn whole(&self, signal: impl Into<Arc<str>>, run: GenerationId) -> Seen {
        let state = self.inner.state.lock().unwrap();
        Seen { key: PublicationKey { generation: run, signal: signal.into(), revision: u64::MAX, ordinal: None }, acquired: acquired_with(&state, run) }
    }

    /// Acquire a group under one lock, so panels of one signal cannot mix shots
    /// just because another publication arrived halfway through their reads.
    pub fn read_views(&self, requests: &[(Generation,Arc<str>,Option<usize>)]) -> Vec<Result<Read>> {
        let mut state = self.inner.state.lock().unwrap();
        requests.iter().map(|(generation,name,width)| {
            let signal = signal_mut(&mut state,generation.id,name)?;
            if let Some(width) = width { return window_read(signal,*width).map(Read::from_window); }
            let event = signal.latest.clone().ok_or(RuntimeError::NoData)?;
            Ok(dataset_read(event))
        }).collect()
    }

    /// Select the same causal front as v2: a camera and its displayed ROI
    /// use the ROI's exact parent, not two independently captured latest values.
    /// Unrelated components never wait for one another; presentation followers
    /// are excluded from the source component by their declaration. `front` is
    /// the asking surface's own last selection, and becomes this one.
    pub fn read_coherent_views(&self, requests:&[(Generation,Arc<str>,Option<usize>)], front:&mut Front) -> Vec<Result<Read>> {
        let mut state=self.inner.state.lock().unwrap();
        let mut selected=coherent_front(&state,requests,front);
        let current:Vec<bool>=requests.iter().map(|(generation,name,_)|state.signals.get(name)==Some(&generation.id)).collect();
        let answers:Vec<Result<Read>>=requests.iter().map(|(generation,name,width)| {
            let read=selected.get(name).ok_or(RuntimeError::NoData)?;
            match width {
                None => Ok(read.clone()),
                Some(width) if read.key().generation==generation.id => {
                    let signal=signal_mut(&mut state,generation.id,name)?;
                    // A front standing behind the newest event keeps the window it was shown
                    // in until it moves: the same picture, with nothing to build or draw.
                    let behind=signal.latest.as_ref().is_some_and(|latest|latest.key!=*read.key());
                    match front.windows.get(&(name.clone(),*width)).filter(|shown|behind && shown.key()==read.key()) {
                        Some(shown) => Ok(shown.clone()),
                        None => window_read_at(signal,*width,read.anchor()).map(Read::from_window),
                    }
                }
                // Kept at a replaced run: the window it was shown in.
                Some(width) => front.windows.get(&(name.clone(),*width)).filter(|shown|shown.key()==read.key()).cloned().ok_or(RuntimeError::NoData),
            }
        }).collect();
        drop(state);
        // A panel given nothing new keeps showing what it showed: that stays its board's.
        let mut previous=std::mem::take(&mut front.selected);
        let mut windows=std::mem::take(&mut front.windows);
        for (((_,name,width),answer),current) in requests.iter().zip(&answers).zip(current) {
            if let Some(read)=previous.remove(name).filter(|_|current && !selected.contains_key(name)) {
                selected.insert(name.clone(),read);
            }
            if let Some(width)=width {
                let key=(name.clone(),*width);
                match answer {
                    Ok(read) => {front.windows.insert(key,read.clone());}
                    Err(_) => if let Some(shown)=windows.remove(&key) {front.windows.insert(key,shown);},
                }
            }
        }
        front.selected=selected;
        answers
    }

    /// Metadata is available before the first sample. Waiting for data must
    /// not hide a known signal's axes or masquerade as a disconnected source.
    pub fn window_schema(&self, generation: &Generation, signal: &str, width: usize) -> Result<Arc<DatasetSchema>> {
        validate_window(width)?;
        let mut state = self.inner.state.lock().unwrap();
        let signal = signal_mut(&mut state,generation.id,signal)?;
        signal.keeps(width)?;
        validate_retention(signal,width)?;
        // A stamped window's axes are its shots' times: the current window's.
        if signal.stamped == Some(true) && signal.latest.is_some() { return Ok(window_read(signal,width)?.schema.clone()); }
        history_schema(signal,width)
    }

    pub fn read_at(&self, key: &PublicationKey) -> Result<Arc<Publication>> {
        let state = self.inner.state.lock().unwrap();
        let signal = signal_ref(&state, key.generation, &key.signal)?;
        signal.latest.iter().chain(signal.history.iter()).find(|p| p.key == *key).cloned()
            .ok_or(RuntimeError::PublicationExpired)
    }

    pub fn retain_history(&self, generation: &Generation, signal: &str, width: usize) -> Result<HistoryLease> {
        validate_window(width)?;
        let mut state = self.inner.state.lock().unwrap();
        let ticket = take_ticket(&mut state)?;
        let signal_state = signal_mut(&mut state, generation.id, signal)?;
        validate_retention(signal_state,width)?;
        signal_state.demands.insert(ticket, width);
        if signal_state.history.is_empty() {
            if let Some(latest) = &signal_state.latest { signal_state.history.push_back(latest.clone()); }
        }
        notify_changes(&state);
        Ok(HistoryLease { inner: Arc::downgrade(&self.inner), generation: generation.id,
            signal: Arc::from(signal), ticket })
    }

    pub fn read_window(&self, generation: &Generation, signal: &str, width: usize) -> Result<Arc<WindowRead>> {
        let mut state = self.inner.state.lock().unwrap();
        window_read(signal_mut(&mut state, generation.id, signal)?,width)
    }

    /// All that is kept of a signal's shots as one window, however full it is: from the oldest of them to the newest.
    pub fn read_retained(&self, generation: &Generation, signal: &str) -> Result<Arc<WindowRead>> {
        let mut state = self.inner.state.lock().unwrap();
        let signal = signal_mut(&mut state, generation.id, signal)?;
        let shot = |kept: Option<&Arc<Publication>>| kept.and_then(|kept| kept.key.ordinal).ok_or(RuntimeError::HistoryNotRetained);
        let width = shot(signal.history.back())? - shot(signal.history.front())? + 1;
        window_read(signal,width as usize)
    }

    pub fn subscribe(&self, generation: &Generation, signals: Vec<Arc<str>>, policy: DeliveryPolicy, start: Start) -> Result<Subscription> {
        self.subscribe_reads(generation, signals.into_iter().map(|signal| ReadRequest {signal, mode:ReadMode::Event}).collect(),policy,start)
    }

    /// Subscribe one run. It ends with that run; a signal's every run is [`Runtime::follow`]'s.
    pub fn subscribe_reads(&self, generation: &Generation, requests: Vec<ReadRequest>, policy: DeliveryPolicy, start: Start) -> Result<Subscription> {
        if requests.is_empty() { return Err(RuntimeError::EmptyBundle); }
        let mut seen = HashMap::new();
        let mut unique = Vec::new();
        for request in requests {
            validate_request(&request.signal,request.mode)?;
            match seen.insert(request.signal.clone(),request.mode) {
                None => unique.push(request),
                Some(mode) if mode == request.mode => {},
                Some(_) => return Err(RuntimeError::InvalidDeclaration("Each subscribed signal requires exactly one read mode".into())),
            }
        }
        validate_policy(policy)?;
        let mut garbage = Garbage::default();
        let result = (|| {
            let mut state = self.inner.state.lock().unwrap();
            if state.closed { return Err(RuntimeError::Closed); }
            let ticket = take_ticket(&mut state)?;
            let run = state.runs.get_mut(&generation.id).ok_or(RuntimeError::UnknownGeneration)?;
            let mut subscriber = Subscriber::new(run,None,unique,policy,Arc::new(Condvar::new()));
            subscriber.attach(run,ticket,start,&mut garbage)?;
            let has_demand = subscriber.requests.iter().any(|request| matches!(request.mode,ReadMode::Window(_)));
            let whole = subscriber.whole;
            state.subscribers.insert(ticket,subscriber);
            if has_demand { notify_changes(&state); }
            Ok(Subscription { inner: Arc::downgrade(&self.inner), ticket, generation: generation.id, whole })
        })();
        drop(garbage);
        result
    }

    /// Follow a signal across its runs, the one that stands now (read from `start`) and every
    /// later one, each from its first event however busy the follower is when it begins: see
    /// [`Follower`]. `bundle`: with the signal, every signal its run declares, as they commit
    /// together.
    pub fn follow(&self, signal: impl Into<Arc<str>>, bundle: bool, mode: ReadMode, policy: DeliveryPolicy, start: Start) -> Result<Follower> {
        let signal = signal.into();
        validate_request(&signal,mode)?;
        validate_policy(policy)?;
        let mut garbage = Garbage::default();
        let result = (|| {
            let mut state = self.inner.state.lock().unwrap();
            if state.closed { return Err(RuntimeError::Closed); }
            let (follower,ticket) = (take_ticket(&mut state)?,take_ticket(&mut state)?);
            let standing = state.signals.get(&signal).copied();
            state.followers.insert(follower,Following { signal, bundle, mode, policy, waiting: VecDeque::new(), taken: None,
                changed: Arc::new(Condvar::new()), interrupted: false, since: 0, makes: Vec::new() });
            if let Some(mut run) = standing.and_then(|id|state.runs.remove(&id)) {
                let admitted = admit(&mut state,follower,ticket,&mut run,start,&mut garbage);
                state.runs.insert(run.token.id,run);
                if let Err(error) = admitted { dismiss(&mut state,follower,&mut garbage); return Err(error); }
                if matches!(mode,ReadMode::Window(_)) { notify_changes(&state); }
            }
            Ok(Follower { inner: Arc::downgrade(&self.inner), ticket: follower })
        })();
        drop(garbage);
        result
    }

    pub fn seal(&self, generation: &Generation, outcome: Value) -> Result<()> {
        if !outcome.is_object() { return Err(RuntimeError::InvalidMetadata); }
        let mut state = self.inner.state.lock().unwrap();
        if !state.runs.get(&generation.id).ok_or(RuntimeError::UnknownGeneration)?.sealed {
            seal_run(&mut state, generation.id, outcome);
            end_with_source(&mut state);
        }
        Ok(())
    }

    /// Keep the data of what is published from now on, as much as `budget_bytes` holds (0: none, and what
    /// was kept is let go). See [`Recent`].
    pub fn keep_recent(&self, budget_bytes: usize) {
        let mut garbage = Vec::new();
        {
            let mut state = self.inner.state.lock().unwrap();
            if budget_bytes == 0 {
                if let Some(recent) = state.recent.take() { garbage.extend(recent.kept.into_iter().map(|(_, publication)| publication)); }
            } else {
                let recent = state.recent.get_or_insert_with(Recent::default);
                recent.budget = budget_bytes;
                recent.shed(crate::journal::now_us(), &mut garbage);
            }
        }
        drop(garbage); // Large buffers are released outside the state lock.
    }

    /// What is kept now (`keep_recent`); the publications are shared, not copied.
    pub fn recent(&self) -> RecentData {
        let state = self.inner.state.lock().unwrap();
        match &state.recent {
            Some(recent) => RecentData { budget: recent.budget, bytes: recent.bytes, publications: recent.kept.iter().cloned().collect() },
            None => RecentData { budget: 0, bytes: 0, publications: Vec::new() },
        }
    }

    /// The memory `keep_recent` pins now and how far back it goes (seconds), without sharing a publication.
    pub fn recent_held(&self) -> (usize, usize, Option<f64>) {
        let state = self.inner.state.lock().unwrap();
        match &state.recent {
            Some(recent) => (recent.budget, recent.bytes, recent.kept.front().map(|(us, _)| crate::journal::now_us().saturating_sub(*us) as f64 / 1e6)),
            None => (0, 0, None),
        }
    }

    pub fn retire(&self, generation: &Generation) -> Result<()> { self.remove(|_| Some(generation.id)) }

    /// Withdraw an owner's run, ended or not (v2 withdraw_owner): its signals leave.
    pub fn withdraw(&self, owner: &str) -> Result<()> { self.remove(|state| state.owners.get(owner).copied()) }

    fn remove(&self, run: impl FnOnce(&State) -> Option<GenerationId>) -> Result<()> {
        let mut old = Vec::new();
        {
            let mut state = self.inner.state.lock().unwrap();
            let id = run(&state).ok_or(RuntimeError::UnknownGeneration)?;
            old.push(remove_run(&mut state, id).ok_or(RuntimeError::UnknownGeneration)?);
            leave_with_source(&mut state, &mut old);
            notify_changes(&state);
        }
        drop(old);
        Ok(())
    }

    pub fn outcome(&self, generation: &Generation) -> Result<Option<Arc<Value>>> {
        Ok(self.inner.state.lock().unwrap().runs.get(&generation.id)
            .ok_or(RuntimeError::UnknownGeneration)?.outcome.clone())
    }

    /// Explicit application shutdown wakes waiters and releases Runtime's
    /// references. Already acquired scientific reads remain independent.
    pub fn close(&self) {
        let mut deliveries = Vec::new();
        let runs;
        {
            let mut state = self.inner.state.lock().unwrap();
            state.closed = true;
            runs = std::mem::take(&mut state.runs);
            state.owners.clear(); state.signals.clear();
            for subscriber in state.subscribers.values_mut() {
                subscriber.terminal = Some(RuntimeError::Closed);
                subscriber.clear_queue(&mut deliveries);
                subscriber.changed.notify_all();
            }
            for following in state.followers.values() { following.changed.notify_all(); }
            notify_changes(&state);
            state.watches.clear();
        }
        drop((runs, deliveries));
    }
}

fn notify_changes(state: &State) {
    for (sender, pending) in state.watches.values() {
        if !pending.swap(true, Ordering::AcqRel) { let _ = sender.try_send(()); }
    }
}

/// One coalesced wake token, never a publication queue. Clear pending before
/// acquiring current views, so a concurrent commit can schedule the next wake.
pub struct ChangeWatch {
    inner: Weak<Inner>, ticket: u64, receiver: Receiver<()>,
    pub pending: Arc<AtomicBool>,
}
impl ChangeWatch {
    pub fn wait(&self) -> Result<()> { self.receiver.recv().map_err(|_| RuntimeError::Closed) }
}
impl Drop for ChangeWatch {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.upgrade() { inner.state.lock().unwrap().watches.remove(&self.ticket); }
    }
}

fn newest<'a>(state: &'a State, signal: &str) -> Option<&'a PublicationKey> { Some(&holds(state, signal)?.signals.get(signal)?.latest.as_ref()?.key) }
fn signal_ref<'a>(state: &'a State, generation: GenerationId, signal: &str) -> Result<&'a Signal> {
    state.runs.get(&generation).ok_or(RuntimeError::UnknownGeneration)?.signals.get(signal)
        .ok_or_else(|| RuntimeError::UnknownSignal(signal.into()))
}
fn signal_mut<'a>(state: &'a mut State, generation: GenerationId, signal: &str) -> Result<&'a mut Signal> {
    state.runs.get_mut(&generation).ok_or(RuntimeError::UnknownGeneration)?.signals.get_mut(signal)
        .ok_or_else(|| RuntimeError::UnknownSignal(signal.into()))
}
fn remove_run(state: &mut State, id: GenerationId) -> Option<Run> {
    let run = state.runs.remove(&id)?;
    crate::journal::note_with("runtime", "retire", || { let (owner, id) = journal_run(&run.token); serde_json::json!({"owner": owner, "run": id}) });
    state.owners.remove(&run.token.owner);
    for name in run.signals.keys() { state.signals.remove(name); }
    for ticket in run.subscribers.iter() {
        if let Some(subscriber) = state.subscribers.get_mut(ticket) { subscriber.end(RuntimeError::UnknownGeneration); }
    }
    Some(run)
}
/// A run ends: nothing is committed to it any more, and whoever reads it is told so behind what it has left for them.
fn seal_run(state: &mut State, id: GenerationId, outcome: Value) {
    let State { runs, subscribers, .. } = &mut *state;
    let Some(run) = runs.get_mut(&id) else { return };
    crate::journal::note_with("runtime", "seal", || {
        let (owner, id) = journal_run(&run.token);
        serde_json::json!({"owner": owner, "run": id, "status": outcome.get("status")})
    });
    run.sealed = true; run.outcome = Some(Arc::new(outcome));
    for ticket in run.subscribers.iter() {
        if let Some(subscriber) = subscribers.get_mut(ticket) { subscriber.end(RuntimeError::Sealed); }
    }
    notify_changes(state);
}
/// Whether a derived run (`begin_derived`) is over: the run it is of has been replaced, or has ended with the publication
/// it answered last.
fn is_over(state: &State, run: &Run) -> bool {
    run.source().filter(|source| source.guarded).is_some_and(|source| source.generation.and_then(|id| state.runs.get(&id))
        .is_none_or(|of| of.sealed && of.signals[&source.signal].latest.as_ref().map(|latest| &latest.key) == run.answered.as_ref()))
}
/// What is derived of a run ends with it, and what is derived of that.
fn end_with_source(state: &mut State) {
    while let Some(id) = state.runs.iter().find(|(_, run)| !run.sealed && is_over(state, run)).map(|(id, _)| *id) {
        seal_run(state, id, serde_json::json!({}));
    }
}
/// What was derived (`begin_derived`) of a signal goes with it, and what was derived of that.
fn leave_with_source(state: &mut State, gone: &mut Vec<Run>) {
    let sourceless = |state: &State| state.runs.iter().find(|(_, run)| run.source()
        .is_some_and(|source| source.guarded && !state.signals.contains_key(&source.signal))).map(|(id, _)| *id);
    while let Some(id) = sourceless(state) { gone.extend(remove_run(state, id)); }
}
/// A standing order goes, with the runs it had yet to take: what was to answer them, nobody is now (`joins_its_source`).
fn dismiss(state: &mut State, follower: u64, garbage: &mut Garbage) {
    let Some(following) = state.followers.remove(&follower) else { return };
    following.changed.notify_all();
    for ticket in following.waiting { detach(state, ticket, garbage); }
    notify_changes(state);
}
fn take_ticket(state: &mut State) -> Result<u64> {
    let ticket = state.next_ticket;
    state.next_ticket = ticket.checked_add(1).ok_or(RuntimeError::CounterExhausted)?;
    Ok(ticket)
}
fn validate_window(width: usize) -> Result<()> {
    if width == 0 || width > i64::MAX as usize { Err(RuntimeError::InvalidWindow) } else { Ok(()) }
}
fn validate_request(signal: &str, mode: ReadMode) -> Result<()> {
    if signal.is_empty() || signal.trim() != signal { return Err(RuntimeError::InvalidDeclaration("A canonical signal is required".into())); }
    if let ReadMode::Window(width) = mode { validate_window(width)?; }
    Ok(())
}
fn validate_policy(policy: DeliveryPolicy) -> Result<()> {
    if let DeliveryPolicy::Exact { max_events, max_referenced_bytes } = policy {
        if max_events == 0 || max_referenced_bytes == 0 { return Err(RuntimeError::InvalidWindow); }
    }
    Ok(())
}

pub struct HistoryLease { inner: Weak<Inner>, generation: GenerationId, signal: Arc<str>, ticket: u64 }
impl HistoryLease {
    pub fn resize(&self, width: usize) -> Result<()> {
        validate_window(width)?;
        let inner = self.inner.upgrade().ok_or(RuntimeError::Closed)?;
        let mut garbage = Vec::new();
        {
            let mut state = inner.state.lock().unwrap();
            let signal = signal_mut(&mut state, self.generation, &self.signal)?;
            validate_retention(signal,width)?;
            let demand = signal.demands.get_mut(&self.ticket).ok_or(RuntimeError::Closed)?;
            if *demand == width { return Ok(()); }
            *demand = width;
            if signal.trim(&mut garbage) { signal.view_epoch += 1; }
            notify_changes(&state);
        }
        drop(garbage);
        Ok(())
    }
}
impl Drop for HistoryLease {
    fn drop(&mut self) {
        let Some(inner) = self.inner.upgrade() else { return; };
        let mut garbage = Vec::new();
        {
            let mut state = inner.state.lock().unwrap();
            if let Ok(signal) = signal_mut(&mut state, self.generation, &self.signal) {
                signal.demands.remove(&self.ticket);
                if signal.trim(&mut garbage) { signal.view_epoch += 1; }
                notify_changes(&state);
            }
        }
        drop(garbage);
    }
}

fn deadline(timeout: Duration) -> Result<Instant> {
    Instant::now().checked_add(timeout).ok_or_else(|| RuntimeError::InvalidDeclaration("Timeout exceeds the monotonic clock range".into()))
}
/// Let go of the lock until something `changed`; None once the deadline has passed.
fn wait_changed<'a>(state: MutexGuard<'a, State>, changed: &Condvar, deadline: Instant) -> Option<MutexGuard<'a, State>> {
    let remaining = deadline.checked_duration_since(Instant::now()).filter(|remaining| !remaining.is_zero())?;
    Some(changed.wait_timeout(state, remaining).unwrap().0)
}

/// What one run commits, in order, until it ends: `Sealed` (or `UnknownGeneration`, a run that
/// left unsealed) once all of it is taken.
pub struct Subscription { inner: Weak<Inner>, ticket: u64, generation: GenerationId, whole: bool }
impl Subscription {
    /// The run it is of.
    pub fn generation(&self) -> GenerationId { self.generation }

    /// Whether each thing it hands over is a whole dataset, in place of the one before (`Storage::Snapshot`): of
    /// those that wait only the newest is left, whatever policy was asked for.
    pub fn whole(&self) -> bool { self.whole }

    /// The next delivery; None at the timeout, or at a wake of the follower that handed it over.
    pub fn next(&self, timeout: Duration) -> Result<Option<Arc<Delivery>>> { self.wait(timeout, Subscriber::take) }

    /// Whether there is a delivery to take, which stays to be taken: false when `next` would answer None.
    pub fn ready(&self, timeout: Duration) -> Result<bool> {
        Ok(self.wait(timeout, |subscriber| (subscriber.owed() > 0).then_some(()))?.is_some())
    }

    fn wait<T>(&self, timeout: Duration, mut ask: impl FnMut(&mut Subscriber) -> Option<T>) -> Result<Option<T>> {
        let inner = self.inner.upgrade().ok_or(RuntimeError::Closed)?;
        let deadline = deadline(timeout)?;
        let mut state = inner.state.lock().unwrap();
        let subscriber = state.subscribers.get_mut(&self.ticket).ok_or(RuntimeError::Closed)?;
        let changed = subscriber.changed.clone();
        // Asking for the next says the last is finished; with nothing committed for it, a
        // board learns here that the source need not wait.
        if std::mem::take(&mut subscriber.in_hand) { notify_changes(&state); }
        loop {
            let State { subscribers, followers, .. } = &mut *state;
            let subscriber = subscribers.get_mut(&self.ticket).ok_or(RuntimeError::Closed)?;
            let following = subscriber.follower.and_then(|follower| followers.get_mut(&follower));
            if following.is_some_and(|following| std::mem::take(&mut following.interrupted)) { return Ok(None); }
            if let Some(answer) = ask(subscriber) { return Ok(Some(answer)); }
            if let Some(error) = &subscriber.terminal { return Err(error.clone()); }
            match wait_changed(state, &changed, deadline) { Some(woken) => state = woken, None => return Ok(None) }
        }
    }
}

/// A signal's runs, one after another (`Runtime::follow`), each as the [`Subscription`] it was
/// given when it began. The runs that begin while another is being read wait for their turn:
/// nothing of them is missed, and nobody has to notice them in time. A follower that takes only
/// the newest is kept, of the runs that went by, the last that had anything; and so is any, of
/// those that publish whole datasets (`Subscription::whole`).
pub struct Follower { inner: Weak<Inner>, ticket: u64 }
/// Which [`Follower`]'s runs something is made of (`Runtime::begin_consuming`, `Runtime::begin_derived`).
#[derive(Clone, Copy, Debug)]
pub struct FollowerTicket(u64);
impl Follower {
    pub fn ticket(&self) -> FollowerTicket { FollowerTicket(self.ticket) }

    /// Of each run it hands over, a run is made that publishes `signals`: they are owed as soon as one of its own is
    /// (`Runtime::standing`).
    pub fn makes(&self, signals: impl IntoIterator<Item = Arc<str>>) {
        let Some(inner) = self.inner.upgrade() else { return };
        if let Some(following) = inner.state.lock().unwrap().followers.get_mut(&self.ticket) { following.makes = signals.into_iter().collect(); }
    }

    /// The next run, as soon as it has begun; None at the timeout or a wake.
    pub fn next(&self, timeout: Duration) -> Result<Option<Subscription>> {
        let inner = self.inner.upgrade().ok_or(RuntimeError::Closed)?;
        let deadline = deadline(timeout)?;
        let mut state = inner.state.lock().unwrap();
        loop {
            if state.closed { return Err(RuntimeError::Closed); }
            let State { subscribers, followers, .. } = &mut *state;
            let following = followers.get_mut(&self.ticket).ok_or(RuntimeError::Closed)?;
            if std::mem::take(&mut following.interrupted) { return Ok(None); }
            if let Some(ticket) = following.waiting.pop_front() {
                following.taken = Some(ticket);
                let run = &subscribers[&ticket];
                return Ok(Some(Subscription { inner: self.inner.clone(), ticket, generation: run.generation, whole: run.whole }));
            }
            let changed = following.changed.clone();
            match wait_changed(state, &changed, deadline) { Some(woken) => state = woken, None => return Ok(None) }
        }
    }

    /// Let go of every run that has begun and was not taken, and of what processors are still to make of what was
    /// acquired so far: the next handed over is of an acquisition that begins after this.
    pub fn skip(&self) -> Result<()> {
        let inner = self.inner.upgrade().ok_or(RuntimeError::Closed)?;
        let mut garbage = Garbage::default();
        {
            let mut state = inner.state.lock().unwrap();
            let since = state.next_ticket;
            let following = state.followers.get_mut(&self.ticket).ok_or(RuntimeError::Closed)?;
            following.since = since;
            for ticket in std::mem::take(&mut following.waiting) { detach(&mut state, ticket, &mut garbage); }
        }
        drop(garbage);
        Ok(())
    }

    /// Its signal, once nothing more comes of that until something is started ([`Runtime::standing`]). Not of one that is
    /// made of what nobody has published yet: the Runtime does not know of that.
    pub fn at_rest(&self) -> Option<Arc<str>> {
        let inner = self.inner.upgrade()?;
        let state = inner.state.lock().unwrap();
        let signal = &state.followers.get(&self.ticket)?.signal;
        let from = made_of(&state, signal, &[]).last()?;
        (holds(&state, from).is_some() && standing(&state, signal, Outlook::default()) == Standing::Settled).then(|| signal.clone())
    }

    /// Interrupt one wait, for the next run or on the run taken, for control work: nothing is consumed.
    pub fn wake(&self) -> Result<()> {
        let inner = self.inner.upgrade().ok_or(RuntimeError::Closed)?;
        let mut state = inner.state.lock().unwrap();
        if state.closed { return Err(RuntimeError::Closed); }
        let following = state.followers.get_mut(&self.ticket).ok_or(RuntimeError::Closed)?;
        following.interrupted = true;
        following.changed.notify_all();
        Ok(())
    }

    /// It hands over no more, and who waits for a run is told so (`Closed`): nothing is owed of it from here on. The run
    /// it handed over last can be read on.
    pub fn end(&self) {
        let Some(inner) = self.inner.upgrade() else { return };
        let mut garbage = Garbage::default();
        dismiss(&mut inner.state.lock().unwrap(), self.ticket, &mut garbage);
        drop(garbage);
    }
}
impl Drop for Follower { fn drop(&mut self) { self.end(); } }

/// A run that was started and has not begun ([`Runtime::starting`]).
#[must_use]
pub struct Starting { inner: Weak<Inner>, ticket: u64 }
impl Drop for Starting {
    /// It has begun, or it never will: then what stands of its signals is of a run before it.
    fn drop(&mut self) {
        let Some(inner) = self.inner.upgrade() else { return };
        let mut state = inner.state.lock().unwrap();
        let State { starting, signals, runs, .. } = &mut *state;
        for signal in starting.remove(&self.ticket).into_iter().flatten().filter(|signal| !starting.values().any(|others| others.contains(signal))).collect::<Vec<_>>() {
            if let Some(run) = signals.get(&signal).and_then(|id| runs.get_mut(id)) { run.passed_over |= run.record.begun < self.ticket; }
        }
        notify_changes(&state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use crate::{AnyBuffer, DType, OwnedBuffer};
    use crate::dataset::Validity;
    use crate::schema::{Axis, Coordinates, Domain, ValueSchema, ValidityContract};

    fn schema() -> Arc<DatasetSchema> {
        let singleton = Domain::new(vec![1], vec![], vec![]).unwrap();
        let axis = |id: &str, len| Axis::new(id.into(), id.into(), "coordinate".into(),
            Coordinates::Index { origin: 0, len }, None, None, None, None).unwrap();
        let cell = Domain::dense(vec![2, 3], vec![axis("y", 2), axis("x", 3)]).unwrap();
        DatasetSchema::new(singleton.clone(), singleton, cell,
            ValueSchema::new(DType::U16, Some("count".into()), None, ValidityContract::Value).unwrap()).unwrap()
    }
    /// A window's record holds its run once and reads as every member's tree.
    #[test]
    fn window_provenance_holds_each_run_once() {
        let (plane, sample) = (Runtime::new(), schema());
        let declare = |signal: &str| vec![Declaration {signal:signal.into(),schema:sample.clone(),storage:Storage::Latest}];
        let camera = plane.begin("camera",declare("frames"),json!({"device_snapshots":{"camera":{"exposure_seconds":0.02}}})).unwrap();
        let derived = plane.begin("derived",declare("value"),json!({"node":"derived"})).unwrap();
        let history = plane.retain_history(&derived,"value",3).unwrap();
        for ordinal in 0..5u64 {
            let parent = plane.commit(&camera,&bundle(&sample,&["frames"],ordinal)).unwrap().publications[0].clone();
            let mut output = bundle(&sample,&["value"],ordinal);
            output.metadata = json!({"records":{"value":{"shot":ordinal}}});
            output.parents = vec![parent];
            plane.commit(&derived,&output).unwrap();
        }
        let window = plane.read_window(&derived,"value",3).unwrap();
        let provenance = Read::from_window(window).provenance();
        let stored = &provenance["window"];
        assert_eq!(stored["acquisition"]["runs"].as_array().unwrap().len(),2);
        assert_eq!(stored.to_string().matches("exposure_seconds").count(),1,"once, not per member");
        let expanded = crate::acquisition::expand_window(stored).unwrap();
        assert_eq!(expanded["width"],json!(3));
        let members = expanded["members"].as_array().unwrap();
        assert_eq!(members.len(),3);
        for (member,shot) in members.iter().zip(2u64..) {
            assert_eq!(member["publication"]["ordinal"],json!(shot));
            assert_eq!(member["publication"]["stream"],"derived");
            assert_eq!(member["event"]["records"]["value"]["shot"],json!(shot));
            assert_eq!(member["run"]["node"],"derived");
            assert_eq!(member["parents"][0]["publication"]["signal"],"frames");
            assert_eq!(member["parents"][0]["run"]["device_snapshots"]["camera"]["exposure_seconds"],json!(0.02));
        }
        drop(history);
    }
    /// A run standing for a saved Figure answers its history in a provenance's run record, not in its metadata.
    #[test]
    fn an_imported_run_answers_its_saved_history_only_in_a_provenance() {
        struct Saved(std::sync::atomic::AtomicUsize);
        impl ImportedRun for Saved {
            fn saved_history(&self) -> Value { self.0.fetch_add(1,Ordering::Relaxed); json!({"source":{},"lineage":{"root":null,"nodes":[],"device_settings":[]}}) }
        }
        let (plane, sample) = (Runtime::new(), schema());
        let saved = Arc::new(Saved(Default::default()));
        let figure = plane.begin_imported("figure",vec![Declaration {signal:"data".into(),schema:sample.clone(),storage:Storage::Latest}],json!({"operation":"figure-import"}),saved.clone()).unwrap();
        let publication = plane.commit(&figure,&bundle(&sample,&["data"],0)).unwrap().publications[0].clone();
        assert!(publication.run().metadata.get(IMPORTED_LINEAGE).is_none());
        assert_eq!(saved.0.load(Ordering::Relaxed),0,"nothing asked for it while publishing");
        let provenance = Read::from_event(publication).provenance();
        assert_eq!(provenance["run"][IMPORTED_LINEAGE]["lineage"]["root"],Value::Null);
        assert_eq!(provenance["run"]["operation"],"figure-import");
        assert_eq!(saved.0.load(Ordering::Relaxed),1);
    }
    fn block(schema: &Arc<DatasetSchema>, value: u16) -> Arc<DataBlock> {
        DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![value; 6]).into(), Validity::Uniform(true), None).unwrap()
    }
    fn bundle(schema: &Arc<DatasetSchema>, signals: &[&str], ordinal: u64) -> Bundle {
        Bundle { inputs: signals.iter().map(|name| Input::Event { signal: (*name).into(), ordinal,
            data: block(schema, ordinal as u16), origin: None, shot_time: None }).collect(), metadata: json!({}), parents: vec![] }
    }

    #[test]
    fn finite_acquisition_provenance_keeps_frozen_ranges_and_shared_parent_facts() {
        let plane = Runtime::new();
        let sample = schema();
        let axis = Axis::new("scan".into(),"scan".into(),"coordinate".into(),
            Coordinates::Index {origin:0,len:3},None,None,None,None).unwrap();
        let full = DatasetSchema::new(sample.domain(DomainRole::Repeat).clone(),Domain::dense(vec![3],vec![axis]).unwrap(),
            sample.domain(DomainRole::Cell).clone(),sample.value().clone()).unwrap();
        let camera = plane.begin("camera",vec![Declaration {signal:"image".into(),schema:sample.clone(),storage:Storage::Latest}],json!({"kind":"camera"})).unwrap();
        let scan = plane.begin("scan",vec![Declaration {signal:"scan".into(),schema:full.clone(),storage:Storage::Finite}],json!({"kind":"scan"})).unwrap();
        let mut source = bundle(&sample,&["image"],0);
        source.metadata = json!({"records":{"image":{"device_settings":{"epoch":0}}}});
        let mut parent = plane.commit(&camera,&source).unwrap().publications[0].clone();
        let mut frozen: Option<(Read,Value)> = None;
        let mut later_facts = None;
        for point in 0..3 {
            if point == 2 {
                source = bundle(&sample,&["image"],1);
                source.metadata = json!({"records":{"image":{"device_settings":{"epoch":1}}}});
                parent = plane.commit(&camera,&source).unwrap().publications[0].clone();
            }
            let mut parents = vec![parent.clone()];
            if point == 2 { parents.push(frozen.as_ref().unwrap().0.anchor().clone()); }
            let delivery = plane.commit(&scan,&Bundle {inputs:vec![Input::Event {signal:"scan".into(),ordinal:point,
                data:block(&sample,point as u16),origin:Some([0,point as usize]),shot_time:None}],
                metadata:json!({"records":{"scan":{"actual_devices":{"rf":{"values":{"frequency":point},"units":{"frequency":"Hz"}}}}}}),
                parents}).unwrap();
            if point == 2 { later_facts = Some((Arc::downgrade(delivery.publications[0].event()),Arc::downgrade(parent.event()))); }
            assert!(Read::from_event(delivery.publications[0].clone()).provenance().get("acquisition").is_none());
            if point == 0 {
                let read = Read::from_canonical(delivery.publications[0].clone());
                let provenance = read.provenance();
                frozen = Some((read,provenance));
            }
        }
        let before = plane.read_views(&[(scan.clone(),"scan".into(),None)]).pop().unwrap().unwrap().provenance();
        let acquired = crate::acquisition::expand_acquisition(&before["acquisition"]).unwrap();
        assert_eq!(acquired["runs"].as_array().unwrap().len(),2);
        assert_eq!(acquired["events"].as_array().unwrap().len(),5,"the shared parent occurs once");
        for (point,range) in acquired["ranges"].as_array().unwrap().iter().enumerate() {
            assert_eq!(range["origin"],json!([0,point])); assert_eq!(range["extent"],json!([1,1]));
            let event = &acquired["events"][range["event"].as_u64().unwrap() as usize];
            assert_eq!(event["record"]["records"]["scan"]["actual_devices"]["rf"]["values"]["frequency"],json!(point));
            let parent = &acquired["events"][event["parents"][0].as_u64().unwrap() as usize];
            assert_eq!(parent["record"]["records"]["image"]["device_settings"]["epoch"],json!(usize::from(point == 2)));
        }
        assert!(matches!(plane.commit(&scan,&Bundle {inputs:vec![Input::Event {signal:"scan".into(),ordinal:3,
            data:block(&sample,9),origin:Some([0,0]),shot_time:None}],metadata:json!({"bad":true}),parents:vec![]}),Err(RuntimeError::InvalidLayout(_))));
        let complete = plane.read_views(&[(scan.clone(),"scan".into(),None)]).pop().unwrap().unwrap();
        assert_eq!(complete.provenance()["acquisition"],before["acquisition"]);
        plane.retire(&scan).unwrap(); plane.retire(&camera).unwrap();
        let restarted = plane.begin("scan",vec![Declaration {signal:"scan".into(),schema:full,storage:Storage::Finite}],json!({"new":true})).unwrap();
        plane.commit(&restarted,&Bundle {inputs:vec![Input::Event {signal:"scan".into(),ordinal:0,
            data:block(&sample,99),origin:Some([0,0]),shot_time:None}],metadata:json!({"new":true}),parents:vec![]}).unwrap();
        let (frozen,expected) = frozen.unwrap();
        assert_eq!(frozen.provenance(),expected,"append, failed overwrite and restart cannot change a saved prefix");
        assert_eq!(complete.provenance()["acquisition"],before["acquisition"]);
        drop((complete,parent));
        let (later,late_parent) = later_facts.unwrap();
        assert!(later.upgrade().is_none(),"an old prefix must not keep future event facts alive");
        assert!(late_parent.upgrade().is_none(),"an old prefix must not keep a future event's ancestors alive");
        assert_eq!(frozen.provenance(),expected);
    }

    #[test]
    fn recent_publications_are_kept_within_a_budget_the_oldest_out_first_whatever_its_signal() {
        let plane = Runtime::new();
        let schema = schema();
        let declare = |signal: &str| Declaration { signal: signal.into(), schema: schema.clone(), storage: Storage::Latest };
        let generation = plane.begin("camera", vec![declare("image"), declare("judged")], json!({})).unwrap();
        // Nothing is kept until it is asked for.
        let first = plane.commit(&generation, &bundle(&schema, &["image", "judged"], 0)).unwrap();
        let weak_first = Arc::downgrade(first.publications[0].data().unwrap());
        drop(first);
        plane.commit(&generation, &bundle(&schema, &["image", "judged"], 1)).unwrap();
        assert!(weak_first.upgrade().is_none() && plane.recent().publications.is_empty());
        // Room for everything: one event of each signal, and what it costs.
        plane.keep_recent(usize::MAX);
        plane.commit(&generation, &bundle(&schema, &["image", "judged"], 2)).unwrap();
        let kept = plane.recent();
        assert_eq!(kept.publications.len(), 2);
        let each = kept.bytes / 2;
        assert!(each > 0 && plane.recent_held().2.is_some());
        drop(kept);
        // Room for four blocks: the last two events of both signals, the same span of each.
        plane.keep_recent(4 * each);
        for ordinal in 3..8 { plane.commit(&generation, &bundle(&schema, &["image", "judged"], ordinal)).unwrap(); }
        let kept = plane.recent();
        let held: Vec<(String, u64)> = kept.publications.iter().map(|(_, publication)| (publication.key().signal.to_string(), publication.key().ordinal.unwrap())).collect();
        assert_eq!(held.len(), 4);
        for signal in ["image", "judged"] {
            let ordinals: Vec<u64> = held.iter().filter(|(of, _)| of == signal).map(|(_, ordinal)| *ordinal).collect();
            assert_eq!(ordinals, [6, 7], "{signal}: {held:?}");
        }
        assert_eq!(kept.bytes, 4 * each);
        assert!(kept.publications.windows(2).all(|pair| pair[0].0 <= pair[1].0), "oldest first");
        // Kept data outlives the Runtime's own latest; let go, it is gone.
        let oldest = Arc::downgrade(kept.publications[0].1.data().unwrap());
        drop(kept);
        assert!(oldest.upgrade().is_some());
        plane.keep_recent(0);
        assert!(oldest.upgrade().is_none() && plane.recent().publications.is_empty());
        assert_eq!(plane.recent_held(), (0, 0, None));
    }

    /// What is kept of a signal is read whole however full it is, and at any width up to the longest it is kept for.
    #[test]
    fn what_is_kept_of_a_signal_is_read_before_it_is_full() {
        let plane = Runtime::new();
        let schema = schema();
        let run = plane.begin("camera", vec![Declaration { signal: "image".into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        assert!(plane.read_retained(&run, "image").is_err(), "nothing was published");
        plane.commit(&run, &bundle(&schema, &["image"], 0)).unwrap();
        assert!(matches!(plane.read_retained(&run, "image"), Err(RuntimeError::HistoryNotRetained)), "nobody has any of it kept");
        let _kept = plane.retain_history(&run, "image", 8).unwrap();
        for ordinal in [1, 2, 4] { plane.commit(&run, &bundle(&schema, &["image"], ordinal)).unwrap(); }
        let shots = |read: Arc<WindowRead>| (read.schema.physical_shape()[1], read.entries().iter().map(|shot| shot.key.ordinal.unwrap()).collect::<Vec<_>>());
        assert_eq!(shots(plane.read_retained(&run, "image").unwrap()), (5, vec![0, 1, 2, 4]), "the shot that is missing has its place");
        assert_eq!(shots(plane.read_window(&run, "image", 2).unwrap()), (2, vec![4]));
        assert!(matches!(plane.read_window(&run, "image", 9), Err(RuntimeError::HistoryNotRetained)));
        for ordinal in 5..14 { plane.commit(&run, &bundle(&schema, &["image"], ordinal)).unwrap(); }
        assert_eq!(shots(plane.read_retained(&run, "image").unwrap()), (8, (6..14).collect()));
    }

    #[test]
    fn demand_history_gaps_frozen_derivation_and_restart_are_one_lifetime() {
        let plane = Runtime::new();
        let schema = schema();
        let generation = plane.begin("camera", vec![Declaration { signal: "image".into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        assert!(matches!(plane.retain_history(&generation,"image",i64::MAX as usize),Err(RuntimeError::InvalidLayout(_))));
        let first = plane.commit(&generation, &bundle(&schema, &["image"], 0)).unwrap();
        let old_key = first.publications[0].key.clone();
        let weak_first = Arc::downgrade(first.publications[0].data().unwrap());
        drop(first);
        plane.commit(&generation, &bundle(&schema, &["image"], 1)).unwrap();
        assert!(weak_first.upgrade().is_none()); // No demand, no hidden history.
        assert!(matches!(plane.read_at(&old_key), Err(RuntimeError::PublicationExpired)));
        let long = plane.retain_history(&generation, "image", 4).unwrap();
        plane.commit(&generation, &bundle(&schema, &["image"], 3)).unwrap();
        plane.commit(&generation, &bundle(&schema, &["image"], 4)).unwrap();
        let frozen = plane.read_window(&generation, "image", 4).unwrap();
        for _ in 0..4 { assert!(Arc::ptr_eq(&frozen, &plane.read_window(&generation, "image", 4).unwrap())); }
        let second_consumer = plane.retain_history(&generation,"image",4).unwrap();
        assert!(Arc::ptr_eq(&frozen,&plane.read_window(&generation,"image",4).unwrap()));
        drop(second_consumer);
        assert!(Arc::ptr_eq(&frozen,&plane.read_window(&generation,"image",4).unwrap()));
        assert_eq!(frozen.entries().len(), 3);
        assert_eq!(frozen.relative_index(frozen.at(-3).unwrap()), Some(-3));
        assert!(frozen.at(-2).is_none()); // Missing ordinal 2 is a real invalid hole.
        assert_eq!(frozen.schema.physical_shape(), &[1,4,2,3]);
        assert_eq!(frozen.placement(frozen.at(0).unwrap()), Some([0,3]));
        assert_eq!(frozen.schema.domain(DomainRole::Point).axes()[0].coordinate(0),
            Some(crate::schema::Coordinate::Integer(-3)));
        let parent = frozen.at(0).unwrap().clone();
        let parent_key = parent.key.clone();
        let parent_weak = Arc::downgrade(parent.data().unwrap());
        let replacement = bundle(&schema, &["image"], 4);
        let replaced = plane.commit(&generation, &replacement).unwrap();
        assert_eq!(replaced.publications[0].key.ordinal, Some(4));
        assert!(replaced.revision.unwrap() > parent_key.revision);
        let new_window = plane.read_window(&generation, "image", 4).unwrap();
        assert_eq!(new_window.entries().len(), 3);
        assert!(Arc::ptr_eq(&new_window.schema,&frozen.schema));
        let short = plane.retain_history(&generation, "image", 1).unwrap();
        drop(long);
        assert_eq!(plane.read_window(&generation, "image", 1).unwrap().entries().len(), 1);
        drop(short);
        assert_eq!(plane.read_window(&generation, "image", 1).unwrap().entries().len(),1);
        assert!(plane.inner.state.lock().unwrap().runs[&generation.id].signals["image"].history.is_empty());
        assert_eq!(frozen.entries().len(), 3); // Lease release cannot revoke acquired reads.
        plane.seal(&generation, json!({"reason":"operator stop"})).unwrap();
        assert_eq!(plane.read_latest(&generation, "image").unwrap().key.ordinal, Some(4));
        let restarted = plane.begin("camera", vec![Declaration { signal: "image".into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        assert_ne!(generation.id, restarted.id);
        assert!(matches!(plane.commit(&generation, &bundle(&schema, &["image"], 5)), Err(RuntimeError::UnknownGeneration)));
        assert!(matches!(plane.seal(&generation, json!({})), Err(RuntimeError::UnknownGeneration)));
        plane.commit(&restarted, &bundle(&schema, &["image"], 0)).unwrap();
        let restarted_lease = plane.retain_history(&restarted,"image",4).unwrap();
        let restarted_view = plane.read_window(&restarted,"image",4).unwrap();
        assert_eq!(restarted_view.schema.domain(DomainRole::Point).axes()[0].id(),
            frozen.schema.domain(DomainRole::Point).axes()[0].id());
        drop(restarted_lease);
        let detached = plane.begin("frozen analysis", vec![Declaration { signal: "answer".into(), schema: schema.clone(), storage: Storage::Snapshot }], json!({})).unwrap();
        assert!(!plane.signals().iter().find(|signal| signal.signal.as_ref() == "answer").unwrap().history_capable);
        assert!(matches!(plane.retain_history(&detached,"answer",4),Err(RuntimeError::InvalidLayout(_))));
        assert!(matches!(plane.read_window(&detached,"answer",1),Err(RuntimeError::InvalidLayout(_))));
        let derived = Bundle { parents: vec![parent.clone()], ..bundle(&schema, &["answer"], 0) };
        let answer = plane.commit(&detached, &derived).unwrap();
        plane.seal(&detached, json!({"complete":true})).unwrap();
        assert_eq!(answer.publications[0].event.parents[0].key, parent_key);
        assert_eq!(answer.publications[0].event.parents[0].run.owner.as_ref(), "camera");
        drop((derived, parent, frozen));
        assert!(parent_weak.upgrade().is_none()); // Causal records retain metadata, not pixels.
        plane.close();
        assert_eq!(answer.publications[0].data().unwrap().values().len(), 6);

        // The v2 same-shot contract follows a displayed ROI's parent, even
        // when raw acquisition is ahead. A nested ROI pins its in-flight
        // input lineage, while retained ROI history does not pin old cameras.
        let plane=Runtime::new();
        let mut board=Front::default();
        let declaration=|name:&str|vec![Declaration {signal:name.into(),schema:schema.clone(),storage:Storage::Latest}];
        let camera=plane.begin("camera",declaration("image"),json!({})).unwrap();
        let shot0=plane.commit(&camera,&bundle(&schema,&["image"],0)).unwrap();
        let camera0=Arc::downgrade(shot0.publications[0].data().unwrap());
        let regions=["image","roi"].map(|of|follow_newest(&plane,of));
        let roi=plane.begin_derived("roi",declaration("roi"),json!({}),shot0.reads[0].key(),Some(regions[0].ticket())).unwrap();
        let roi_history=plane.retain_history(&roi,"roi",4).unwrap();
        plane.commit(&roi,&Bundle {parents:vec![shot0.reads[0].anchor().clone()],..bundle(&schema,&["roi"],0)}).unwrap();
        drop(shot0);
        let nested_input=plane.read_views(&[(roi.clone(),"roi".into(),None)]).pop().unwrap().unwrap();
        let nested=plane.begin_derived("nested",declaration("nested"),json!({}),nested_input.key(),Some(regions[1].ticket())).unwrap();
        let shot1=plane.commit(&camera,&bundle(&schema,&["image"],1)).unwrap();
        let front=plane.read_coherent_views(&[(camera.clone(),"image".into(),None),(roi.clone(),"roi".into(),None)],&mut board);
        assert!(front.iter().all(|read|read.as_ref().unwrap().key().ordinal==Some(0)));
        drop(front);
        let window_requests=vec![(camera.clone(),"image".into(),None),(roi.clone(),"roi".into(),Some(4))];
        let first=plane.read_coherent_views(&window_requests,&mut board);
        let repeated=plane.read_coherent_views(&window_requests,&mut board);
        assert!(first[1].as_ref().unwrap().same_read(repeated[1].as_ref().unwrap()));
        drop((first,repeated));
        plane.commit(&roi,&Bundle {parents:vec![shot1.reads[0].anchor().clone()],..bundle(&schema,&["roi"],1)}).unwrap();
        drop(shot1);
        plane.commit(&camera,&bundle(&schema,&["image"],2)).unwrap();
        plane.commit(&nested,&Bundle {parents:vec![nested_input.anchor().clone()],..bundle(&schema,&["nested"],0)}).unwrap();
        let requests=vec![(camera.clone(),"image".into(),None),(roi.clone(),"roi".into(),None),(nested.clone(),"nested".into(),None)];
        let front=plane.read_coherent_views(&requests,&mut board);
        assert!(front.iter().all(|read|read.as_ref().unwrap().key().ordinal==Some(0)));
        drop((front,nested_input));
        let new_input=plane.read_views(&[(roi.clone(),"roi".into(),None)]).pop().unwrap().unwrap();
        plane.commit(&nested,&Bundle {parents:vec![new_input.anchor().clone()],..bundle(&schema,&["nested"],1)}).unwrap();
        let front=plane.read_coherent_views(&requests,&mut board);
        assert!(front.iter().all(|read|read.as_ref().unwrap().key().ordinal==Some(1)));
        assert_eq!(plane.read_window(&roi,"roi",4).unwrap().entries().len(),2);
        assert!(camera0.upgrade().is_none());
        drop((front,new_input,roi_history));
        // Presentation-paced fit followers must not hold the raw component.
        let current=plane.read_views(&[(camera.clone(),"image".into(),None)]).pop().unwrap().unwrap();
        let fit=plane.begin_derived("fit",declaration("fit"),json!({}),current.key(),None).unwrap();
        plane.commit(&fit,&Bundle {parents:vec![current.anchor().clone()],..bundle(&schema,&["fit"],2)}).unwrap();
        plane.commit(&camera,&bundle(&schema,&["image"],3)).unwrap();
        let front=plane.read_coherent_views(&[(camera.clone(),"image".into(),None),(fit,"fit".into(),None)],&mut board);
        assert_eq!(front[0].as_ref().unwrap().key().ordinal,Some(3));
        assert_eq!(front[1].as_ref().unwrap().key().ordinal,Some(2));
        plane.seal(&camera,json!({})).unwrap();
        let final_shot=plane.read_views(&[(camera.clone(),"image".into(),None)]).pop().unwrap().unwrap();
        let terminal=plane.begin_derived("terminal",declaration("terminal"),json!({}),final_shot.key(),None).unwrap();
        let terminal_bundle=Bundle {parents:vec![final_shot.anchor().clone()],..bundle(&schema,&["terminal"],3)};
        plane.commit(&terminal,&terminal_bundle).unwrap();
        let mismatched=Bundle {parents:vec![plane.read_latest(&roi,"roi").unwrap()],..bundle(&schema,&["terminal"],4)};
        assert!(matches!(plane.commit(&terminal,&mismatched),Err(RuntimeError::InvalidLayout(_))));
        assert_eq!(plane.read_latest(&terminal,"terminal").unwrap().key.ordinal,Some(3));
        let next_camera=plane.begin("camera",declaration("image"),json!({})).unwrap();
        plane.commit(&next_camera,&bundle(&schema,&["image"],0)).unwrap();
        // Ownership is checked inside the same lock as the actual mutation:
        // both an old pending commit and a new old-source route are superseded.
        assert!(matches!(plane.commit(&terminal,&terminal_bundle),Err(RuntimeError::SourceSuperseded)));
        assert!(matches!(plane.begin_derived("expired",declaration("expired"),json!({}),final_shot.key(),None),Err(RuntimeError::SourceSuperseded)));
        assert_eq!(plane.read_latest(&terminal,"terminal").unwrap().key.ordinal,Some(3));
        // A region bound to the replaced run is still its panel's derivation: the picture keeps
        // the last shot it showed until the region answers the next run, then both move on.
        let front=plane.read_coherent_views(&[(next_camera.clone(),"image".into(),None),(roi.clone(),"roi".into(),None)],&mut board);
        assert_eq!((front[0].as_ref().unwrap().key().generation,front[0].as_ref().unwrap().key().ordinal),(camera.id(),Some(3)));
        let next0=plane.read_latest(&next_camera,"image").unwrap();
        plane.seal(&roi,json!({"reason":"replaced"})).unwrap();
        let roi=plane.begin_derived("roi",declaration("roi"),json!({}),next0.key(),Some(regions[0].ticket())).unwrap();
        plane.commit(&roi,&Bundle {parents:vec![next0.clone()],..bundle(&schema,&["roi"],0)}).unwrap();
        let front=plane.read_coherent_views(&[(next_camera.clone(),"image".into(),None),(roi,"roi".into(),None)],&mut board);
        assert!(front.iter().all(|read|read.as_ref().unwrap().shot_roots().iter().all(|root|root.0==next_camera.id())
            && read.as_ref().unwrap().key().ordinal==Some(0)));
    }

    #[test]
    fn a_shot_and_everything_derived_from_it_are_shown_together() {
        // v2's same-shot group is lineage: the camera frames, Occupancy's judgement
        // and counts, Frame Survival of the judgement, a Derive of the counts and an
        // ROI of the frames show one shot together. The group is at its slowest
        // member's shot (the ROI answers at display cadence, not every shot) and
        // moves on with it; a fit, computed on the shown picture, holds nothing.
        let plane=Runtime::new();let schema=schema();
        let declaration=|names:&[&str]|names.iter().map(|name|Declaration {signal:(*name).into(),schema:schema.clone(),storage:Storage::Latest}).collect::<Vec<_>>();
        let of=|source:&Arc<Publication>,names:&[&str],ordinal|Bundle {parents:vec![source.clone()],..bundle(&schema,names,ordinal)};
        let ordinals=|reads:Vec<Result<Read>>|reads.into_iter().map(|read|read.unwrap().key().ordinal.unwrap()).collect::<Vec<_>>();
        let camera=plane.begin("camera",declaration(&["frames"]),json!({})).unwrap();
        let [judging,cutting]=[(),()].map(|_|follow_newest(&plane,"frames"));
        let occupancy=plane.begin_consuming("occupancy",declaration(&["occupied","counts"]),json!({}),"frames".into(),Some(camera.id()),Some(judging.ticket())).unwrap();
        let survival=plane.begin_consuming("survival",declaration(&["survival"]),json!({}),"occupied".into(),Some(occupancy.id()),None).unwrap();
        let derive=plane.begin_consuming("derive",declaration(&["scaled"]),json!({}),"counts".into(),Some(occupancy.id()),None).unwrap();
        // One shot through the camera, Occupancy and Derive: (frames, occupied).
        let shot=|ordinal| {
            let frames=plane.commit(&camera,&bundle(&schema,&["frames"],ordinal)).unwrap().publications[0].clone();
            let judged=plane.commit(&occupancy,&of(&frames,&["occupied","counts"],ordinal)).unwrap();
            plane.commit(&derive,&of(&judged.publications[1],&["scaled"],ordinal)).unwrap();
            (frames,judged.publications[0].clone())
        };
        let survive=|occupied:&Arc<Publication>,ordinal| {plane.commit(&survival,&of(occupied,&["survival"],ordinal)).unwrap();};
        let (frames0,occupied0)=shot(0);
        survive(&occupied0,0);
        let roi=plane.begin_derived("roi",declaration(&["roi_mean"]),json!({}),frames0.key(),Some(cutting.ticket())).unwrap();
        let fit=plane.begin_derived("fit",declaration(&["amplitude"]),json!({}),frames0.key(),None).unwrap();
        plane.commit(&roi,&of(&frames0,&["roi_mean"],0)).unwrap();
        plane.commit(&fit,&of(&frames0,&["amplitude"],0)).unwrap();
        let tree=vec![(camera.clone(),"frames".into(),None),(occupancy.clone(),"occupied".into(),None),(occupancy.clone(),"counts".into(),None),
            (survival.clone(),"survival".into(),Some(4)),(derive.clone(),"scaled".into(),Some(4)),(roi.clone(),"roi_mean".into(),Some(4))];
        let _windows=[(&survival,"survival"),(&derive,"scaled"),(&roi,"roi_mean")].map(|(run,name)|plane.retain_history(run,name,4).unwrap());
        let mut board=Front::default();
        assert_eq!(ordinals(plane.read_coherent_views(&tree,&mut board)),[0;6]);
        // Shot 1: every per-shot member has it, the ROI has not answered it: the group is at the ROI's shot.
        let (_,occupied1)=shot(1);
        survive(&occupied1,1);
        assert_eq!(ordinals(plane.read_coherent_views(&tree,&mut board)),[0;6]);
        // Shot 2: the ROI answers it, Frame Survival is slow and has not: none moves on alone.
        let (frames2,occupied2)=shot(2);
        plane.commit(&roi,&of(&frames2,&["roi_mean"],2)).unwrap();
        assert_eq!(ordinals(plane.read_coherent_views(&tree,&mut board)),[0;6]);
        survive(&occupied2,2);
        assert_eq!(ordinals(plane.read_coherent_views(&tree,&mut board)),[2;6]);
        // The camera, Occupancy, Derive and the ROI two shots on: the group waits at Frame Survival's.
        let (frames3,_)=shot(3);
        let (frames4,_)=shot(4);
        plane.commit(&roi,&of(&frames4,&["roi_mean"],4)).unwrap();
        plane.commit(&fit,&of(&frames3,&["amplitude"],3)).unwrap();
        let shown=plane.read_coherent_views(&tree,&mut board);
        assert!(shown.iter().all(|read|read.as_ref().unwrap().shot_roots()==shown[0].as_ref().unwrap().shot_roots()));
        assert_eq!(ordinals(shown),[2;6]);
        // The fit follows the picture it was computed on; it holds no group, and a board without Frame Survival is not held by it.
        let mut with_fit=tree.clone();with_fit.push((fit.clone(),"amplitude".into(),None));
        assert_eq!(ordinals(plane.read_coherent_views(&with_fit,&mut Front::default())),[2,2,2,2,2,2,3]);
        assert_eq!(ordinals(plane.read_coherent_views(&[tree[0].clone(),tree[1].clone(),tree[4].clone(),tree[5].clone()],&mut Front::default())),[4;4]);
        // A processor is no derived owner: it still commits its replaced source run's
        // queue. Finished, with the next run before it, it is still its source's member: that
        // run's pictures wait at the last shot both have until it has judged one, then move on with it.
        plane.seal(&camera,json!({})).unwrap();
        let next=plane.begin("camera",declaration(&["frames"]),json!({})).unwrap();
        let next0=plane.commit(&next,&bundle(&schema,&["frames"],0)).unwrap().publications[0].clone();
        plane.commit(&occupancy,&of(&frames3,&["occupied","counts"],5)).unwrap();
        plane.seal(&occupancy,json!({})).unwrap();
        let pair=vec![(next.clone(),"frames".into(),None),(occupancy,"occupied".into(),None)];
        assert_eq!(ordinals(plane.read_coherent_views(&pair,&mut board)),[3,5]);
        let occupancy=plane.begin_consuming("occupancy",declaration(&["occupied","counts"]),json!({}),"frames".into(),Some(next.id()),Some(judging.ticket())).unwrap();
        let pair=vec![(next.clone(),"frames".into(),None),(occupancy.clone(),"occupied".into(),None)];
        assert_eq!(ordinals(plane.read_coherent_views(&pair,&mut board)),[3,5]);
        plane.commit(&occupancy,&of(&next0,&["occupied","counts"],0)).unwrap();
        assert_eq!(ordinals(plane.read_coherent_views(&pair,&mut board)),[0,0]);
    }

    #[test]
    fn siblings_commit_atomically_and_exact_overflow_does_not_stall_latest() {
        let plane = Runtime::new(); let schema = schema();
        let mut board=Front::default();
        let generation = plane.begin("paired", ["a","b"].into_iter().map(|name|
            Declaration { signal: name.into(), schema: schema.clone(), storage: Storage::Latest }).collect(), json!({})).unwrap();
        let exact = plane.subscribe(&generation, vec!["a".into(),"b".into()],
            DeliveryPolicy::Exact { max_events: 2, max_referenced_bytes: 1024 }, Start::Next).unwrap();
        let latest = plane.subscribe(&generation, vec!["a".into()], DeliveryPolicy::Latest, Start::Next).unwrap();
        let first = plane.commit(&generation, &bundle(&schema, &["a","b"], 0)).unwrap();
        assert!(Arc::ptr_eq(first.publications[0].event(), first.publications[1].event()));
        let region=follow_newest(&plane,"a");
        let child=plane.begin_derived("child",vec![Declaration {signal:"child".into(),schema:schema.clone(),storage:Storage::Latest}],
            json!({}),first.publications[0].key(),Some(region.ticket())).unwrap();
        plane.commit(&child,&Bundle {parents:vec![first.publications[0].clone()],..bundle(&schema,&["child"],0)}).unwrap();
        let mut invalid = bundle(&schema, &["a","missing"], 1);
        let same_data=block(&self::schema(),1); // Equal, separately rebuilt schema.
        if let Input::Event {data,..}=&mut invalid.inputs[0] {*data=same_data.clone();}
        assert!(matches!(plane.commit(&generation, &invalid), Err(RuntimeError::UnknownSignal(_))));
        assert_eq!(plane.read_latest(&generation,"a").unwrap().key.revision, 1);
        if let Input::Event {signal,..}=&mut invalid.inputs[1] {*signal="b".into();}
        assert_eq!(plane.commit(&generation, &invalid).unwrap().revision, Some(2));
        let canonical = plane.read_latest(&generation,"a").unwrap();
        assert!(Arc::ptr_eq(canonical.data().unwrap().schema(),&schema));
        assert_eq!(canonical.data().unwrap().values().as_bytes().as_ptr(), same_data.values().as_bytes().as_ptr());
        assert_eq!(plane.commit(&generation, &bundle(&schema, &["a","b"], 2)).unwrap().revision, Some(3));
        let sibling_front=plane.read_coherent_views(&[(generation.clone(),"b".into(),None),(child,"child".into(),None)],&mut board);
        assert!(sibling_front.iter().all(|read|read.as_ref().unwrap().key().ordinal==Some(0)));
        assert!(matches!(exact.next(Duration::ZERO), Err(RuntimeError::SubscriptionOverflow {events:3,..})));
        let delivered = latest.next(Duration::ZERO).unwrap().unwrap();
        assert_eq!(delivered.revision, Some(3)); assert_eq!(delivered.publications.len(), 1);
        let current = plane.subscribe(&generation, vec!["a".into()], DeliveryPolicy::Latest, Start::Current).unwrap();
        assert_eq!(current.next(Duration::ZERO).unwrap().unwrap().revision, None);
        plane.commit(&generation, &bundle(&schema, &["a"], 3)).unwrap();
        assert_eq!(plane.read_latest(&generation,"b").unwrap().key.ordinal, Some(2));
        let snapshot = plane.subscribe(&generation,vec!["a".into(),"b".into(),"a".into()],DeliveryPolicy::Latest,Start::Current).unwrap()
            .next(Duration::ZERO).unwrap().unwrap();
        assert_eq!(snapshot.revision,None);
        assert_eq!(snapshot.publications.len(),2);
        assert_eq!(snapshot.publications[0].key.revision,4);
        assert_eq!(snapshot.publications[1].key.revision,3);
        plane.seal(&generation, json!({"complete":true})).unwrap();
        assert_eq!(latest.next(Duration::ZERO).unwrap().unwrap().revision, Some(4));
        assert!(matches!(latest.next(Duration::ZERO), Err(RuntimeError::Sealed)));

        // The same atomic contract applies when each signal is an append-only
        // finite scan: a bad sibling cannot install half a scan point.
        let axis = Axis::new("scan".into(),"scan".into(),"coordinate".into(),
            Coordinates::Index {origin:0,len:3},None,None,None,None).unwrap();
        let full = DatasetSchema::new(schema.domain(DomainRole::Repeat).clone(),
            Domain::dense(vec![3],vec![axis]).unwrap(),schema.domain(DomainRole::Cell).clone(),schema.value().clone()).unwrap();
        let finite = plane.begin("paired", ["a","b"].into_iter().map(|name|
            Declaration {signal:name.into(),schema:full.clone(),storage:Storage::Finite}).collect(),json!({})).unwrap();
        let finite_reads = plane.subscribe_reads(&finite,vec![ReadRequest {signal:"a".into(),mode:ReadMode::Dataset}],
            DeliveryPolicy::Exact {max_events:3,max_referenced_bytes:36},Start::Next).unwrap();
        let finite_events = plane.subscribe(&finite,vec!["a".into()],
            DeliveryPolicy::Exact {max_events:3,max_referenced_bytes:36},Start::Next).unwrap();
        let mut sample = bundle(&schema,&["a","b"],0);
        for input in &mut sample.inputs {if let Input::Event {origin,..}=input {*origin=Some([0,0]);}}
        let frozen = plane.commit(&finite,&sample).unwrap();
        let prefix = frozen.publications[0].canonical().unwrap();
        assert_eq!(prefix.schema().physical_shape(),&[1,3,2,3]);
        assert_eq!(prefix.holes(),2);
        if let Input::Event {origin,..}=&mut sample.inputs[0] {*origin=Some([0,1]);}
        for input in &mut sample.inputs {if let Input::Event {ordinal,..}=input {*ordinal=1;}}
        assert!(matches!(plane.commit(&finite,&sample),Err(RuntimeError::InvalidLayout(_))));
        assert_eq!(plane.read_latest(&finite,"a").unwrap().key.revision,1);
        if let Input::Event {origin,..}=&mut sample.inputs[1] {*origin=Some([0,1]);}
        if let Input::Event {data,..}=&mut sample.inputs[0] {*data=block(&schema,1);}
        let second = plane.commit(&finite,&sample).unwrap();
        assert_eq!(second.revision,Some(2));
        assert_eq!(second.publications[0].canonical().unwrap().holes(),1);
        assert_eq!(prefix.holes(),2);
        assert_eq!(prefix.payload_bytes(),12);
        assert_eq!(second.publications[0].canonical().unwrap().payload_bytes(),24);
        // Each event pins its own block and its siblings' (12 bytes each), not its run's prefix.
        let cross_run = plane.follow("a",false,ReadMode::Dataset,
            DeliveryPolicy::Exact {max_events:8,max_referenced_bytes:35},Start::Current).unwrap();
        plane.seal(&finite,json!({"reason":"operator stop"})).unwrap();
        assert_eq!(plane.read_latest(&finite,"a").unwrap().canonical().unwrap().written_cells(),2);
        plane.retire(&finite).unwrap();
        assert!(Arc::ptr_eq(prefix.segments().next().unwrap().data(),frozen.publications[0].data().unwrap()));
        for holes in [2,1] {
            let delivery = finite_reads.next(Duration::ZERO).unwrap().unwrap();
            assert!(matches!(delivery.reads[0].kind(),ReadKind::Canonical(event) if event.canonical().unwrap().holes()==holes));
            assert!(delivery.reads[0].is_complete_dataset());
            let event = finite_events.next(Duration::ZERO).unwrap().unwrap();
            assert!(matches!(event.reads[0].kind(),ReadKind::Event(_)));
            assert!(!event.reads[0].is_complete_dataset());
            assert_eq!(event.publications[0].storage(),Storage::Finite);
        }
        assert!(matches!(finite_reads.next(Duration::ZERO),Err(RuntimeError::Sealed)));
        let restarted = plane.begin("paired",vec![Declaration {signal:"a".into(),schema:full.clone(),storage:Storage::Finite}],json!({})).unwrap();
        let mut next = bundle(&schema,&["a"],0);
        if let Input::Event {origin,..}=&mut next.inputs[0] {*origin=Some([0,0]);}
        plane.commit(&restarted,&next).unwrap();
        // The runs waiting for a follower share its bound: the one over it fails, not the one before it.
        let (first,second) = (cross_run.next(Duration::ZERO).unwrap().unwrap(),cross_run.next(Duration::ZERO).unwrap().unwrap());
        assert_eq!((first.generation(),second.generation()),(finite.id(),restarted.id()));
        assert_eq!(first.next(Duration::ZERO).unwrap().unwrap().reads[0].key().revision,2);
        assert!(matches!(first.next(Duration::ZERO),Err(RuntimeError::Sealed)));
        assert!(matches!(second.next(Duration::ZERO),Err(RuntimeError::SubscriptionOverflow {events:2,referenced_bytes:36})));

        // An invalid sample is an acquired one, and a read of its dataset outlives its run.
        let plane=Runtime::new();
        let declared=plane.begin("scan",vec![Declaration {signal:"scan".into(),schema:full,storage:Storage::Finite}],json!({})).unwrap();
        let declared_schema=plane.schema(&declared,"scan").unwrap();
        let invalid=DataBlock::new(schema.clone(),OwnedBuffer::from_vec(vec![1u16;6]).into(),Validity::Uniform(false),None).unwrap();
        plane.commit(&declared,&Bundle {inputs:vec![Input::Event {signal:"scan".into(),ordinal:0,
            data:invalid,origin:Some([0,0]),shot_time:None}],metadata:json!({}),parents:vec![]}).unwrap();
        let held=plane.read_views(&[(declared.clone(),"scan".into(),None)]).pop().unwrap().unwrap();
        plane.retire(&declared).unwrap();
        assert_eq!(held.anchor().canonical().unwrap().written_cells(),1);

        // The same complete-Dataset input atomically carries a partial image
        // and its empty companion without pretending either is a new shot.
        let replacement=plane.begin("snapshot",["image","status"].into_iter().map(|signal|Declaration {
            signal:signal.into(),schema:declared_schema.clone(),storage:Storage::Snapshot}).collect(),json!({})).unwrap();
        let events=plane.subscribe(&replacement,vec!["image".into(),"status".into()],DeliveryPolicy::Exact {max_events:1,max_referenced_bytes:12},Start::Next).unwrap();
        let data=held.anchor().canonical().unwrap().clone().with_window(Some((-3,0))).unwrap();
        let zero=DatasetStore::new(declared_schema.clone()).snapshot();
        let publish=|image:Snapshot,status:Snapshot|plane.commit(&replacement,&Bundle {inputs:vec![
            Input::Dataset {signal:"image".into(),ordinal:None,snapshot:image},
            Input::Dataset {signal:"status".into(),ordinal:None,snapshot:status}],metadata:json!({}),parents:vec![]});
        let replaced=publish(data.clone(),zero.clone()).unwrap();
        assert!(replaced.publications.iter().all(|value|value.data().is_none() && value.key.ordinal.is_none()));
        assert!(Arc::ptr_eq(replaced.publications[0].event(),replaced.publications[1].event()));
        assert_eq!(replaced.publications[0].canonical().unwrap().window(),Some((-3,0)));
        let event=events.next(Duration::ZERO).unwrap().unwrap();
        assert_eq!(event.reads.iter().map(|read|(read.key(),read.is_complete_dataset())).collect::<Vec<_>>(),
            replaced.publications.iter().map(|value|(value.key(),true)).collect::<Vec<_>>());
        assert_eq!(plane.read_latest(&replacement,"image").unwrap().canonical().unwrap().written_cells(),1);
        publish(zero.clone(),data).unwrap();
        assert_eq!(plane.read_latest(&replacement,"image").unwrap().canonical().unwrap().written_cells(),0);
        let invalid=DatasetStore::new(schema.clone()).snapshot();
        assert!(matches!(publish(zero.clone(),invalid),Err(RuntimeError::SchemaChanged(_))));
        assert_eq!(plane.read_latest(&replacement,"status").unwrap().canonical().unwrap().written_cells(),1);
    }

    /// Of datasets published whole the newest is all there is to take, whatever was asked for: of those of one run, and
    /// of the runs that wait for their turn. A run of events among them is kept as it was asked for.
    #[test]
    fn of_whole_datasets_only_the_newest_waits() {
        let (plane,schema)=(Runtime::new(),schema());
        let follower=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Next).unwrap();
        for (storage,values) in [(Storage::Snapshot,1..3),(Storage::Latest,3..5),(Storage::Snapshot,5..7),(Storage::Snapshot,7..8),(Storage::Snapshot,8..11),(Storage::Snapshot,0..0)] {
            let run=plane.begin("of",vec![Declaration {signal:"image".into(),schema:schema.clone(),storage}],json!({})).unwrap();
            for value in values {
                let mut said=bundle(&schema,&["image"],value);
                if storage==Storage::Snapshot {
                    let snapshot=Snapshot::whole(block(&schema,value as u16)).unwrap();
                    said.inputs=vec![Input::Dataset {signal:"image".into(),ordinal:Some(value),snapshot}];
                }
                plane.commit(&run,&said).unwrap();
            }
            plane.seal(&run,json!({})).unwrap();
        }
        let mut taken=vec![];
        while let Some(run)=follower.next(Duration::ZERO).unwrap() {
            let mut of_it=vec![];
            while let Ok(Some(delivery))=run.next(Duration::ZERO) {of_it.push(delivery.reads[0].key().ordinal.unwrap());}
            taken.push((run.whole(),of_it));
        }
        assert_eq!(taken,[(false,vec![3,4]),(true,vec![10]),(true,vec![])]);
    }

    /// The shots a derived signal keeps for its group are bounded by what they hold, whole datasets too.
    #[test]
    fn the_shots_kept_for_a_group_are_bounded_by_what_they_hold() {
        let half=GROUP_BYTES/2;
        let sample=schema();
        let axis=Axis::new("x".into(),"x".into(),"coordinate".into(),Coordinates::Index {origin:0,len:half/2},None,None,None,None).unwrap();
        let large=DatasetSchema::new(sample.domain(DomainRole::Repeat).clone(),sample.domain(DomainRole::Point).clone(),
            Domain::dense(vec![half/2],vec![axis]).unwrap(),sample.value().clone()).unwrap();
        for storage in [Storage::Latest,Storage::Snapshot] {
            let plane=Runtime::new();
            let source=plane.begin("source",vec![Declaration {signal:"image".into(),schema:sample.clone(),storage:Storage::Latest}],json!({})).unwrap();
            let made=plane.begin_consuming("made",vec![Declaration {signal:"made".into(),schema:large.clone(),storage}],json!({}),"image".into(),Some(source.id()),None).unwrap();
            let events:Vec<_>=(0..3).map(|ordinal| {
                let parent=plane.commit(&source,&bundle(&sample,&["image"],ordinal)).unwrap().publications[0].clone();
                let data=DataBlock::new(large.clone(),OwnedBuffer::from_vec(vec![0u16;half/2]).into(),Validity::Uniform(true),None).unwrap();
                let input=if storage==Storage::Snapshot {Input::Dataset {signal:"made".into(),ordinal:Some(ordinal),snapshot:Snapshot::whole(data).unwrap()}}
                    else {Input::Event {signal:"made".into(),ordinal,data,origin:None,shot_time:None}};
                Arc::downgrade(&plane.commit(&made,&Bundle {inputs:vec![input],metadata:json!({}),parents:vec![parent]}).unwrap().publications[0])
            }).collect();
            assert_eq!(events.iter().map(|event|event.upgrade().is_some()).collect::<Vec<_>>(),[false,true,true],"{storage:?}");
        }
    }

    /// Who takes only the newest has the newest of each signal, though its run commits them apart.
    #[test]
    fn the_newest_of_each_signal_waits_though_they_are_committed_apart() {
        let (plane,schema)=(Runtime::new(),schema());
        let run=plane.begin("of",["a","b"].map(|signal|Declaration {signal:signal.into(),schema:schema.clone(),storage:Storage::Latest}).into(),json!({})).unwrap();
        let latest=plane.subscribe(&run,vec!["a".into(),"b".into()],DeliveryPolicy::Latest,Start::Next).unwrap();
        for (ordinal,signals) in [&["a","b"][..],&["a"],&["b"],&["a"],&["a"]].into_iter().enumerate() {plane.commit(&run,&bundle(&schema,signals,ordinal as u64)).unwrap();}
        let waiting:Vec<_>=std::iter::from_fn(||latest.next(Duration::ZERO).unwrap()).map(|delivery|
            delivery.publications.iter().map(|event|(event.key().signal.to_string(),event.key().ordinal.unwrap())).collect::<Vec<_>>()).collect();
        assert_eq!(waiting,[[("b".to_owned(),2)],[("a".to_owned(),4)]]);
    }

    #[test]
    fn exact_delivery_order_survives_concurrent_publication_and_seal() {
        let plane = Runtime::new(); let schema = schema();
        let changes = plane.watch_changes().unwrap();
        let pending = changes.pending.clone();
        let transient = plane.watch_changes().unwrap();
        let registration = Arc::downgrade(&transient.pending);
        drop(transient);
        assert!(registration.upgrade().is_none());
        let acknowledge = || {
            assert_eq!(changes.receiver.try_recv(), Ok(()));
            assert!(matches!(changes.receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));
            assert!(pending.swap(false, Ordering::AcqRel));
        };
        let generation = plane.begin("source", vec![Declaration {signal:"value".into(),schema:schema.clone(),storage:Storage::Latest}],json!({})).unwrap();
        let history = plane.retain_history(&generation,"value",4).unwrap();
        acknowledge(); // Begin and demand changes coalesce into one token.
        history.resize(4).unwrap();
        assert!(matches!(changes.receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));
        history.resize(3).unwrap(); history.resize(4).unwrap();
        acknowledge();
        let metadata = plane.window_schema(&generation,"value",4).unwrap();
        assert!(Arc::ptr_eq(&plane.schema(&generation,"value").unwrap(),&schema));
        assert!(matches!(plane.read_latest(&generation,"value"),Err(RuntimeError::NoData)));
        let follower = plane.follow("value",false,ReadMode::Event,DeliveryPolicy::Exact {max_events:128,max_referenced_bytes:4096},Start::Next).unwrap();
        let exact = follower.next(Duration::ZERO).unwrap().unwrap();
        plane.commit(&generation, &bundle(&schema, &["value"], 0)).unwrap();
        follower.wake().unwrap(); follower.wake().unwrap();
        assert!(exact.next(Duration::ZERO).unwrap().is_none()); // Control wake leaves ordinal 0 queued.
        let producer = plane.clone(); let token = generation.clone();
        let thread = std::thread::spawn(move || {
            for ordinal in 1..128 { producer.commit(&token,&bundle(&schema,&["value"],ordinal)).unwrap(); }
            producer.seal(&token,json!({"complete":true})).unwrap();
        });
        for ordinal in 0..128 {
            let delivery = exact.next(Duration::from_secs(2)).unwrap().unwrap();
            assert_eq!(delivery.revision,Some(ordinal+1));
            assert_eq!(delivery.publications[0].key.ordinal,Some(ordinal));
        }
        thread.join().unwrap();
        assert!(matches!(exact.next(Duration::ZERO),Err(RuntimeError::Sealed)));
        acknowledge(); // All 128 commits and seal leave one bounded, payload-free wake.
        plane.seal(&generation, json!({})).unwrap();
        assert!(matches!(changes.receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));
        let held = plane.read_latest(&generation,"value").unwrap();
        assert!(Arc::ptr_eq(&metadata,&plane.read_window(&generation,"value",4).unwrap().schema));
        drop(history);
        acknowledge();
        plane.retire(&generation).unwrap();
        acknowledge();
        plane.close();
        changes.wait().unwrap();
        assert!(pending.load(Ordering::Acquire));
        assert!(matches!(changes.wait(), Err(RuntimeError::Closed)));
        drop(plane);
        assert_eq!(held.key.ordinal,Some(127));
        assert!(matches!(exact.next(Duration::ZERO),Err(RuntimeError::Closed)));

        // Adjacent exact windows share their forty owners, but each retains
        // its original revision even after source history and the run disappear.
        let plane = Runtime::new();
        let schema = self::schema();
        let generation = plane.begin("source",vec![Declaration {signal:"value".into(),schema:schema.clone(),storage:Storage::Latest}],json!({})).unwrap();
        let warm = plane.retain_history(&generation,"value",40).unwrap();
        let first = plane.commit(&generation,&bundle(&schema,&["value"],0)).unwrap();
        let weak = Arc::downgrade(first.publications[0].data().unwrap());
        drop(first);
        for ordinal in 1..40 { plane.commit(&generation,&bundle(&schema,&["value"],ordinal)).unwrap(); }
        let request = || ReadRequest {signal:"value".into(),mode:ReadMode::Window(40)};
        let windows = plane.subscribe_reads(&generation,vec![request(),request()],
            DeliveryPolicy::Exact {max_events:82,max_referenced_bytes:81*12},Start::Current).unwrap();
        let overflow = plane.subscribe_reads(&generation,vec![request()],
            DeliveryPolicy::Exact {max_events:82,max_referenced_bytes:41*12},Start::Current).unwrap();
        drop(warm);
        assert_eq!(plane.signals()[0].history_capacity,40);
        for ordinal in 40..81 { plane.commit(&generation,&bundle(&schema,&["value"],ordinal)).unwrap(); }
        assert!(matches!(overflow.next(Duration::ZERO),Err(RuntimeError::SubscriptionOverflow {events:3,referenced_bytes:504})));
        drop(overflow);
        plane.seal(&generation,json!({})).unwrap();
        plane.retire(&generation).unwrap();
        let mut frozen = None;
        for ordinal in 39..81 {
            let delivery = windows.next(Duration::ZERO).unwrap().unwrap();
            assert_eq!(delivery.reads.len(),1);
            assert_eq!(delivery.revision,if ordinal==39 {None} else {Some(ordinal+1)});
            let ReadKind::Window(window) = delivery.reads[0].kind() else { panic!("exact window") };
            assert_eq!(window.latest.ordinal,Some(ordinal));
            assert_eq!(window.at(-39).unwrap().key.ordinal,Some(ordinal-39));
            assert_eq!(window.at(0).unwrap().key,delivery.publications[0].key);
            assert!(delivery.reads[0].is_complete_dataset());
            if ordinal==39 { frozen=Some(window.clone()); }
        }
        assert!(matches!(windows.next(Duration::ZERO),Err(RuntimeError::Sealed)));
        assert!(weak.upgrade().is_some());
        drop(frozen);
        assert!(weak.upgrade().is_none());
    }

    /// Run `owner` declaring `signals`, one event per `ordinals`, sealed when `end`.
    fn run_of(plane:&Runtime,schema:&Arc<DatasetSchema>,owner:&str,signals:&[&str],ordinals:std::ops::Range<u64>,end:bool) -> Generation {
        let run=plane.begin(owner,signals.iter().map(|name|Declaration {signal:(*name).into(),schema:schema.clone(),storage:Storage::Latest}).collect(),json!({})).unwrap();
        for ordinal in ordinals {plane.commit(&run,&bundle(schema,signals,ordinal)).unwrap();}
        if end {plane.seal(&run,json!({})).unwrap();}
        run
    }
    /// The next run a follower has, now.
    fn taken(follower:&Follower) -> Subscription {follower.next(Duration::ZERO).unwrap().expect("a run")}
    /// Who is to make something of the newest of `signal`, and has taken nothing of it yet.
    fn follow_newest(plane:&Runtime,signal:&str) -> Follower {
        plane.follow(signal,false,ReadMode::Event,DeliveryPolicy::Latest,Start::Current).unwrap()
    }
    /// The ordinals of what a run still has for its reader, and how it then ends (None: it is live).
    fn rest(run:&Subscription) -> (Vec<u64>,Option<RuntimeError>) {
        let mut ordinals=Vec::new();
        loop {
            match run.next(Duration::ZERO) {
                Ok(Some(delivery)) => {assert_eq!(delivery.generation,run.generation());ordinals.push(delivery.reads[0].key().ordinal.unwrap());}
                Ok(None) => return (ordinals,None),
                Err(error) => return (ordinals,Some(error)),
            }
        }
    }

    #[test]
    fn a_follower_has_every_run_of_its_signal_from_its_first_event() {
        // However long nobody takes them, and replaced by the next run meanwhile: each run waits
        // whole behind the one before it, with the window its reads were asked in.
        let (plane,schema)=(Runtime::new(),schema());
        let follow=plane.follow("image",false,ReadMode::Window(3),DeliveryPolicy::Exact {max_events:5,max_referenced_bytes:60},Start::Current).unwrap();
        assert!(follow.next(Duration::ZERO).unwrap().is_none());
        let first=run_of(&plane,&schema,"camera",&["image"],0..3,true);
        assert_eq!(plane.signals()[0].history_capacity,3);
        let second=run_of(&plane,&schema,"camera",&["image"],0..2,true);
        for (generation,count) in [(first,3),(second,2)] {
            let run=taken(&follow);
            assert_eq!(run.generation(),generation.id);
            for ordinal in 0..count {
                assert!(run.ready(Duration::ZERO).unwrap());
                let delivery=run.next(Duration::ZERO).unwrap().unwrap();
                let ReadKind::Window(window)=delivery.reads[0].kind() else {panic!("followed window")};
                assert_eq!((window.latest.ordinal,window.entries().len()),(Some(ordinal),ordinal as usize+1));
                assert!(window.entries().iter().all(|entry|entry.key.generation==generation.id));
            }
            assert!(matches!(run.ready(Duration::ZERO),Err(RuntimeError::Sealed)));
            assert!(matches!(run.next(Duration::ZERO),Err(RuntimeError::Sealed)));
        }
        assert!(follow.next(Duration::ZERO).unwrap().is_none());
        // A run waited for from another thread, and what it commits before that thread looks.
        let waiting=std::thread::spawn(move || {
            let run=follow.next(Duration::from_secs(10)).unwrap().unwrap();
            assert_eq!(run.next(Duration::from_secs(10)).unwrap().unwrap().reads[0].key().ordinal,Some(0));
            follow
        });
        let third=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        drop(waiting.join().unwrap());
        // Nobody follows it any more: no history is kept for it.
        plane.commit(&third,&bundle(&schema,&["image"],1)).unwrap();
        assert_eq!((plane.signals()[0].history_capacity,plane.signals()[0].retained_events),(0,0));
        assert!(plane.inner.state.lock().unwrap().subscribers.is_empty());
    }

    #[test]
    fn a_follower_of_a_bundle_takes_what_its_run_commits_together() {
        let (plane,schema)=(Runtime::new(),schema());
        let standing=run_of(&plane,&schema,"judge",&["b","a"],0..2,false);
        let follow=plane.follow("b",true,ReadMode::Event,DeliveryPolicy::Follow,Start::Replay).unwrap();
        let names=|delivery:&Delivery|delivery.publications.iter().map(|event|event.key.signal.to_string()).collect::<Vec<_>>();
        let run=taken(&follow);
        // What stands is read in the order the signals are listed in, a commit in its own.
        assert_eq!(names(&run.next(Duration::ZERO).unwrap().unwrap()),["a","b"]);
        plane.commit(&standing,&bundle(&schema,&["b","a"],2)).unwrap();
        assert_eq!(names(&run.next(Duration::ZERO).unwrap().unwrap()),["b","a"]);
        plane.seal(&standing,json!({})).unwrap();
        // Another run of the owner that no longer declares the signal is none of its follower's.
        run_of(&plane,&schema,"judge",&["a"],0..1,true);
        assert!(follow.next(Duration::ZERO).unwrap().is_none());
        // One without an event is handed over all the same, and says it ended with none.
        let empty=run_of(&plane,&schema,"judge",&["a","b","c"],0..0,false);
        let run=taken(&follow);
        assert!(!run.ready(Duration::ZERO).unwrap());
        plane.seal(&empty,json!({})).unwrap();
        assert!(matches!(run.ready(Duration::ZERO),Err(RuntimeError::Sealed)));
    }

    #[test]
    fn a_follower_of_the_newest_keeps_one_run_of_those_that_went_by() {
        let (plane,schema)=(Runtime::new(),schema());
        let standing=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        let latest=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Latest,Start::Current).unwrap();
        for ordinal in 1..20 {plane.commit(&standing,&bundle(&schema,&["image"],ordinal)).unwrap();}
        plane.seal(&standing,json!({})).unwrap();
        assert_eq!(rest(&taken(&latest)),(vec![19],Some(RuntimeError::Sealed)));
        // However often its source starts again, no queue of runs builds up: the last with an
        // event, whose newest is still owed, and the one that stands.
        for _ in 0..20 {
            run_of(&plane,&schema,"camera",&["image"],0..2,true);
            run_of(&plane,&schema,"camera",&["image"],0..0,true);
        }
        run_of(&plane,&schema,"camera",&["image"],0..4,false);
        assert_eq!(plane.inner.state.lock().unwrap().subscribers.len(),2);
        assert_eq!(rest(&taken(&latest)),(vec![1],Some(RuntimeError::Sealed)));
        assert_eq!(rest(&taken(&latest)),(vec![3],None));
        assert!(latest.next(Duration::ZERO).unwrap().is_none());
    }

    #[test]
    fn runs_waiting_for_a_follower_share_its_bound_and_only_the_one_over_it_fails() {
        let (plane,schema)=(Runtime::new(),schema());
        let bound=DeliveryPolicy::Exact {max_events:3,max_referenced_bytes:1024};
        let follow=plane.follow("image",false,ReadMode::Event,bound,Start::Next).unwrap();
        run_of(&plane,&schema,"camera",&["image"],0..3,true);
        // The run in its reader's hands is bounded alone: the next has the whole bound again.
        let held=taken(&follow);
        run_of(&plane,&schema,"camera",&["image"],0..2,true);
        run_of(&plane,&schema,"camera",&["image"],0..2,true);
        run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let ended=Some(RuntimeError::Sealed);
        assert_eq!(rest(&held),(vec![0,1,2],ended.clone()));
        assert_eq!(rest(&taken(&follow)),(vec![0,1],ended.clone()));
        assert!(matches!(rest(&taken(&follow)),(ordinals,Some(RuntimeError::SubscriptionOverflow {events:4,..})) if ordinals.is_empty()));
        assert_eq!(rest(&taken(&follow)),(vec![0],ended));
    }

    #[test]
    fn a_follower_can_let_the_runs_that_stand_go_and_be_interrupted() {
        let (plane,schema)=(Runtime::new(),schema());
        run_of(&plane,&schema,"camera",&["image"],0..2,true);
        let follow=plane.follow("image",false,ReadMode::Window(4),DeliveryPolicy::Follow,Start::Current).unwrap();
        run_of(&plane,&schema,"camera",&["image"],0..2,false);
        assert_eq!(plane.signals()[0].history_capacity,4);
        follow.skip().unwrap();
        assert_eq!(plane.signals()[0].history_capacity,0,"nor is history kept for a run let go");
        assert!(follow.next(Duration::ZERO).unwrap().is_none());
        assert!(plane.inner.state.lock().unwrap().subscribers.is_empty());
        plane.withdraw("camera").unwrap();
        let next=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        // A wake ends one wait, for a run or on the one taken, and takes nothing from either.
        let long=Duration::from_secs(60);
        follow.wake().unwrap();
        assert!(follow.next(long).unwrap().is_none());
        let run=follow.next(long).unwrap().unwrap();
        assert_eq!(run.generation(),next.id);
        follow.wake().unwrap(); follow.wake().unwrap();
        assert!(!run.ready(long).unwrap());
        assert_eq!(rest(&run),(vec![0],None));
        plane.close();
        assert!(matches!(follow.next(long),Err(RuntimeError::Closed)));
        assert!(matches!(run.next(long),Err(RuntimeError::Closed)));
        assert!(matches!(follow.wake(),Err(RuntimeError::Closed)));
    }

    /// From its end on nothing is owed of a follower: the runs that waited for their turn are let go, who waits for one is
    /// told at once, and the one it handed over is read on.
    #[test]
    fn a_follower_that_has_ended_owes_nothing() {
        let (plane,schema)=(Runtime::new(),schema());
        let follow=|| {
            let follow=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Next).unwrap();
            follow.makes(["level".into()]);
            follow
        };
        let follower=follow();
        run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let held=taken(&follower);
        run_of(&plane,&schema,"camera",&["image"],0..1,true);
        assert_eq!(plane.standing("level"),Standing::Owed);
        follower.end();
        assert_eq!((plane.standing("level"),plane.inner.state.lock().unwrap().subscribers.len()),(Standing::Settled,1));
        assert_eq!(rest(&held),(vec![0],Some(RuntimeError::Sealed)));
        // The run that stands is handed over first.
        let (follower,since)=(follow(),Instant::now());
        assert_eq!(rest(&taken(&follower)),(vec![],Some(RuntimeError::Sealed)));
        let waited=std::thread::scope(|scope| {
            let waits=scope.spawn(||follower.next(Duration::from_secs(60)));
            std::thread::sleep(Duration::from_millis(20));
            follower.end();
            waits.join().unwrap()
        });
        assert!(matches!(waited,Err(RuntimeError::Closed)) && since.elapsed()<Duration::from_secs(30));
    }

    /// A scan that asks for a new acquisition is not handed what a processor makes only then of an old one,
    /// however many processors its source comes through.
    #[test]
    fn what_a_processor_is_late_to_make_of_an_old_acquisition_is_no_new_one() {
        let (plane,schema)=(Runtime::new(),schema());
        let of=|owner:&str,signal:&str,source:&str,run:GenerationId| plane.begin_consuming(owner,
            vec![Declaration {signal:signal.into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),source.into(),Some(run),None).unwrap();
        // Occupancy, and Frame Survival after it, on one run of the camera.
        let judge=|camera:&Generation| {
            let occupancy=of("occupancy","occupied","image",camera.id);
            let survival=of("survival","survival","occupied",occupancy.id);
            for run in [&occupancy,&survival] {plane.seal(run,json!({})).unwrap();}
            survival.id
        };
        let old=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let scan=plane.follow("survival",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
        let taken=|| scan.next(Duration::ZERO).unwrap().map(|run|run.generation());
        assert_eq!((Some(judge(&old)),None),(taken(),taken()),"unasked, each run is as good as another");
        scan.skip().unwrap();
        judge(&old);
        assert_eq!(taken(),None);
        // The new acquisition is one, be it replaced by yet another before the processors come to it.
        let new=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let read=plane.subscribe(&new,vec!["image".into()],DeliveryPolicy::Follow,Start::Current).unwrap();
        let newer=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        assert_eq!([judge(&new),judge(&newer)].map(Some),[taken(),taken()]);
        drop(read);
        scan.skip().unwrap();
        judge(&newer);
        judge(&new);
        assert_eq!(taken(),None,"nor is one that is gone");
    }

    /// What a panel derives of a run ends with it, by whatever steps, and whoever derives it need not see that end: once the
    /// last of it is answered, with something or with nothing, or once another run stands in its place.
    #[test]
    fn what_is_derived_ends_with_its_source() {
        let (plane,schema)=(Runtime::new(),schema());
        let derive=|owner:&str,of:&Arc<Publication>| plane.begin_derived(owner,vec![Declaration {signal:owner.into(),schema:schema.clone(),storage:Storage::Latest}],
            json!({}),of.key(),None).unwrap();
        let answer=|run:&Generation,of:&Arc<Publication>| plane.commit(run,&Bundle {parents:vec![of.clone()],..bundle(&schema,&[run.owner()],of.key().ordinal.unwrap())})
            .unwrap().publications[0].clone();
        let ended=|runs:[&Generation;3]| runs.map(|run|plane.outcome(run).unwrap().is_some());
        let camera=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        let first=plane.read_latest(&camera,"image").unwrap();
        let (roi,fit)=(derive("roi",&first),derive("fit",&first));
        let mean=answer(&roi,&first);
        let nested=derive("nested",&mean);
        for (run,of) in [(&fit,&first),(&nested,&mean)] {answer(run,of);}
        let follower=plane.subscribe(&nested,vec!["nested".into()],DeliveryPolicy::Follow,Start::Next).unwrap();
        let last=plane.commit(&camera,&bundle(&schema,&["image"],1)).unwrap().publications[0].clone();
        plane.seal(&camera,json!({})).unwrap();
        assert_eq!(ended([&roi,&nested,&fit]),[false;3],"the last shot is still to be answered");
        let mean=answer(&roi,&last);
        assert_eq!(ended([&roi,&nested,&fit]),[true,false,false]);
        // Nothing came of the last shot for the fit; what is not of its source it cannot have answered.
        assert!(matches!(plane.answered(&fit,mean.key()),Err(RuntimeError::InvalidLayout(_))));
        plane.answered(&fit,last.key()).unwrap();
        assert_eq!(ended([&roi,&nested,&fit]),[true,false,true]);
        answer(&nested,&mean);
        assert_eq!(rest(&follower),(vec![1],Some(RuntimeError::Sealed)),"who follows it takes the last and is told");
        // Of a run that has ended, what is made of its last shot ends as it is made.
        let again=derive("fit",&last);
        answer(&again,&last);
        assert!(plane.outcome(&again).unwrap().is_some());
        // The next run, replaced with its last shot unanswered.
        let next=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        let first=plane.read_latest(&next,"image").unwrap();
        let roi=derive("roi",&first);
        let nested=derive("nested",&answer(&roi,&first));
        let fit=derive("fit",&first);
        plane.commit(&next,&bundle(&schema,&["image"],1)).unwrap();
        plane.seal(&next,json!({})).unwrap();
        assert_eq!(ended([&roi,&nested,&fit]),[false;3]);
        run_of(&plane,&schema,"camera",&["image"],0..0,false);
        assert_eq!(ended([&roi,&nested,&fit]),[true,false,true],"what is of the region has its last answer to make");
    }

    /// What is derived of a signal, by whatever steps, is its last once it is of the run that stands and that has ended;
    /// between the end of that run and its own last it lacks that.
    #[test]
    fn what_is_derived_is_settled_once_it_is_of_what_stands() {
        use Standing::{Closing,Open,Owed,Settled};
        let (plane,schema)=(Runtime::new(),schema());
        let derive=|owner:&str,source:&str| {
            let run=plane.signals().into_iter().find(|item|&*item.signal==source).unwrap().generation;
            let read=plane.read_latest(&run,source).unwrap();
            let made=plane.begin_derived(owner,vec![Declaration {signal:owner.into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),read.key(),None).unwrap();
            plane.commit(&made,&Bundle {parents:vec![read],..bundle(&schema,&[owner],0)}).unwrap();
            made
        };
        let standing=|| ["image","roi","nested"].map(|signal|plane.standing(signal));
        assert_eq!(standing(),[Settled;3],"nothing of them is to come");
        run_of(&plane,&schema,"camera",&["image"],0..1,true);
        for (owner,source) in [("roi","image"),("nested","roi")] {derive(owner,source);}
        assert_eq!(standing(),[Settled;3]);
        // The next run owes its first, and what is derived is made anew of it.
        let open=run_of(&plane,&schema,"camera",&["image"],0..0,false);
        assert_eq!(standing(),[Owed;3]);
        plane.seal(&open,json!({})).unwrap();
        assert_eq!(standing(),[Settled;3],"it ended with nothing: what was derived before it stays");
        assert_eq!(plane.stale("nested"),Some(Stale::Unpublished("image".into())));
        let next=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        assert_eq!((standing(),plane.stale("nested")),([Open,Owed,Owed],None));
        derive("roi","image");
        assert_eq!(standing(),[Open,Open,Owed],"its run goes on, and what is of it");
        // Its last shot is one what is derived has yet to answer.
        plane.commit(&next,&bundle(&schema,&["image"],1)).unwrap();
        plane.seal(&next,json!({})).unwrap();
        assert_eq!(standing(),[Settled,Closing,Owed]);
        assert!(plane.behind("roi",seen(&plane,"roi").as_ref(),&plane.moment("roi")),"its last is still to be made");
        let roi=plane.signals().into_iter().find(|item|&*item.signal=="roi").unwrap().generation;
        plane.commit(&roi,&Bundle {parents:vec![plane.read_latest(&next,"image").unwrap()],..bundle(&schema,&["roi"],1)}).unwrap();
        assert_eq!(standing(),[Settled,Settled,Owed]);
        derive("nested","roi");
        assert_eq!(standing(),[Settled;3]);
        // Made otherwise from now on, it owes that whatever its source does, until it is there: not only begun.
        run_of(&plane,&schema,"camera",&["image"],0..1,false);
        plane.outdated(&plane.signals().into_iter().find(|item|&*item.signal=="roi").unwrap().generation).unwrap();
        assert_eq!(standing(),[Open,Owed,Owed]);
        assert_eq!(plane.awaited("nested"),Some(("roi".into(),Some("image".into()))));
        derive("roi","image");
        assert_eq!(standing(),[Open,Open,Owed]);
        plane.begin_derived("fit",vec![Declaration {signal:"fit".into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),&plane.newest("image").unwrap(),None).unwrap();
        assert_eq!(plane.standing("fit"),Owed);
    }

    /// A run is known from its start on: until it has published, what stands is of the run before, and so is what is made of
    /// that. One that ends without having published leaves that standing, and it is said of it.
    #[test]
    fn what_a_started_run_is_to_publish_is_owed() {
        use Standing::{Open,Owed,Settled};
        let (plane,schema)=(Runtime::new(),schema());
        let follower=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
        follower.makes(["occupied".into()]);
        let start=||plane.starting(["image".into()]);
        let standing=||["image","roi","occupied"].map(|signal|plane.standing(signal));
        let over=||["image","roi","occupied"].map(|signal|plane.stale(signal).is_some());
        let derive=|| {
            let last=plane.newest("image").unwrap();
            let made=plane.begin_derived("roi",vec![Declaration {signal:"roi".into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),&last,None).unwrap();
            let read=plane.read_latest(&plane.signals().into_iter().find(|item|&*item.signal=="image").unwrap().generation,"image").unwrap();
            plane.commit(&made,&Bundle {parents:vec![read],..bundle(&schema,&["roi"],0)}).unwrap();
        };
        let judge=|camera:&Generation| {
            let taken=follower.next(Duration::ZERO).unwrap().unwrap();
            let started=plane.starting(["occupied".into()]);
            let run=plane.begin_consuming("occupancy",vec![Declaration {signal:"occupied".into(),schema:schema.clone(),storage:Storage::Latest}],
                json!({}),"image".into(),Some(camera.id()),Some(follower.ticket())).unwrap();
            drop(started);
            plane.commit(&run,&bundle(&schema,&["occupied"],0)).unwrap();
            plane.seal(&run,json!({})).unwrap();
            drop(taken);
        };
        // The first ever: nothing stands, and it is owed all the same.
        assert_eq!(standing(),[Settled;3]);
        let started=start();
        assert_eq!(standing(),[Owed,Settled,Owed],"of the region nobody has said that there is to be one");
        assert!(plane.behind("image",None,&plane.moment("image")));
        assert_eq!([plane.awaited("image"),plane.awaited("occupied"),plane.awaited("roi")],[Some(("image".into(),None)),Some(("image".into(),None)),None]);
        drop(started);
        assert_eq!((standing(),over()),([Settled;3],[false;3]),"it never came to anything, and nothing stands");
        let started=start();
        let first=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        drop(started);
        derive();
        judge(&first);
        assert_eq!((standing(),over()),([Settled;3],[false;3]));
        // The next: what stands is not of it.
        let (last,before)=(seen(&plane,"image"),plane.moment("image"));
        let started=start();
        assert_eq!(standing(),[Owed;3]);
        let after=plane.moment("image");
        let behind=|seen:&Option<Seen>|[&before,&after].map(|then|plane.behind("image",seen.as_ref(),then));
        assert_eq!(behind(&last),[false,true],"who had asked before has all there was");
        let next=run_of(&plane,&schema,"camera",&["image"],0..0,false);
        drop(started);
        assert_eq!(standing(),[Owed;3],"it has begun, and still published nothing");
        plane.commit(&next,&bundle(&schema,&["image"],0)).unwrap();
        assert_eq!(standing(),[Open,Owed,Owed]);
        assert_eq!(plane.awaited("occupied"),Some(("occupied".into(),Some("image".into()))));
        assert_eq!(behind(&last),[false,true],"who asked after the start is given something of that run");
        assert_eq!(behind(&seen(&plane,"image")),[false;2]);
        derive();
        plane.seal(&next,json!({})).unwrap();
        judge(&next);
        assert_eq!((standing(),over()),([Settled;3],[false;3]));
        // One that ends with nothing, told by another that knew of it: the first to let go of it says nothing yet.
        let (asked,started)=(start(),start());
        drop(asked);
        assert_eq!((standing(),over()),([Owed;3],[false;3]));
        drop(started);
        assert_eq!((standing(),over()),([Settled;3],[true;3]));
        assert_eq!(plane.stale("roi"),Some(Stale::Unpublished("image".into())));
        let started=start();
        assert_eq!(standing(),[Owed;3]);
        run_of(&plane,&schema,"camera",&["image"],0..1,true);
        drop(started);
        assert_eq!((standing(),over()),([Settled,Owed,Owed],[false;3]));
        // Its processor comes to nothing on it.
        drop(plane.starting(["occupied".into()]));
        drop(follower.next(Duration::ZERO).unwrap());
        assert_eq!((plane.standing("occupied"),plane.stale("occupied")),(Settled,Some(Stale::Unpublished("occupied".into()))));
    }

    /// What a processor makes of a run is open while that goes on. Of one that is over it lacks its last until it is over
    /// too: who reads as soon as the camera has stopped is given all of it. What was made of it, by one at rest since, is
    /// of the last run all the same.
    #[test]
    fn a_processor_is_still_at_the_last_of_a_run_that_is_over() {
        use Standing::{Closing,Open,Settled};
        let (plane,schema)=(Runtime::new(),schema());
        let follower=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
        follower.makes(["level".into()]);
        let camera=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        let hand=taken(&follower);
        let level=plane.begin_consuming("level",vec![Declaration {signal:"level".into(),schema:schema.clone(),storage:Storage::Latest}],
            json!({}),"image".into(),Some(camera.id()),Some(follower.ticket())).unwrap();
        plane.commit(&level,&bundle(&schema,&["level"],0)).unwrap();
        let standing=||["image","level"].map(|signal|plane.standing(signal));
        assert_eq!(standing(),[Open;2]);
        plane.commit(&camera,&bundle(&schema,&["image"],1)).unwrap();
        plane.seal(&camera,json!({})).unwrap();
        let (then,first)=(plane.moment("level"),seen(&plane,"level"));
        assert_eq!((standing(),plane.awaited("level")),([Settled,Closing],Some(("level".into(),Some("image".into())))));
        let kept=plane.begin_consuming("kept",vec![Declaration {signal:"kept".into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),"level".into(),Some(level.id()),None).unwrap();
        plane.commit(&kept,&bundle(&schema,&["kept"],0)).unwrap();
        plane.seal(&kept,json!({})).unwrap();
        assert_eq!(plane.stale("kept"),None);
        plane.commit(&level,&bundle(&schema,&["level"],1)).unwrap();
        assert!(plane.behind("level",seen(&plane,"level").as_ref(),&then),"nobody knows yet that this was its last");
        drop(hand);
        assert_eq!(standing(),[Settled,Closing],"it has gone through that run, and may still sum it up");
        plane.commit(&level,&bundle(&schema,&["level"],2)).unwrap();
        plane.seal(&level,json!({})).unwrap();
        assert_eq!(standing(),[Settled;2]);
        assert_eq!([first,seen(&plane,"level")].map(|seen|plane.behind("level",seen.as_ref(),&then)),[true,false]);
    }

    /// What nobody makes anew stays of the run it was made of: from the start of another one of its source on that is said
    /// of it, and of what is made of it. What follows its source is to have it anew, and what was made of no one run is of
    /// none before.
    #[test]
    fn what_nobody_makes_anew_is_known_to_be_of_an_earlier_run() {
        let (plane,schema)=(Runtime::new(),schema());
        let make=|name:&str,source:&str,of:Option<&Generation>,follower:Option<&Follower>| {
            let run=plane.begin_consuming(name,vec![Declaration {signal:name.into(),schema:schema.clone(),storage:Storage::Latest}],
                json!({}),source.into(),of.map(Generation::id),follower.map(Follower::ticket)).unwrap();
            plane.commit(&run,&bundle(&schema,&[name],0)).unwrap();
            plane.seal(&run,json!({})).unwrap();
            run
        };
        let left=|signal:&str,source:&str|Some(Stale::Left {signal:signal.into(),source:source.into()});
        let stale=||["occupied","counts","scanned"].map(|signal|plane.stale(signal));
        let first=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let follower=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
        follower.makes(["occupied".into()]);
        let hand=taken(&follower);
        let judged=make("occupied","image",Some(&first),Some(&follower));
        drop(hand);
        make("counts","occupied",Some(&judged),None);
        make("scanned","image",None,None);
        assert_eq!(stale(),[None,None,None]);
        // Its source is started again: who follows it is to judge that, who counted the judged is at rest.
        let started=plane.starting(["image".into()]);
        assert_eq!((stale(),plane.standing("occupied")),([None,left("counts","occupied"),None],Standing::Owed));
        let next=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        drop(started);
        let hand=taken(&follower);
        let judged=make("occupied","image",Some(&next),Some(&follower));
        drop(hand);
        assert_eq!(stale(),[None,left("counts","occupied"),None]);
        make("counts","occupied",Some(&judged),None);
        assert_eq!(stale(),[None,None,None]);
        // Nobody follows it any more: one start of its source, and both are of the run before.
        drop(follower);
        assert_eq!(stale(),[None,None,None]);
        let started=plane.starting(["image".into()]);
        assert_eq!(stale(),[left("occupied","image"),left("occupied","image"),None]);
        drop(started);
        let unpublished=||Some(Stale::Unpublished("image".into()));
        assert_eq!(stale(),[unpublished(),unpublished(),None],"that came to nothing");
        let last=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        assert_eq!(stale(),[left("occupied","image"),left("occupied","image"),None]);
        // A run of its source is over with nothing of it published: making it anew would not help.
        plane.seal(&last,json!({})).unwrap();
        run_of(&plane,&schema,"camera",&["image"],0..0,true);
        assert_eq!(stale(),[unpublished(),unpublished(),None]);
    }

    /// What something was made of can go, and its maker can be given a source that has yet to publish: what stands was made
    /// before, whether anybody follows that or not, until there is something of it.
    #[test]
    fn what_has_nothing_to_be_made_of_is_known_to_have_been_made_before() {
        let (plane,schema)=(Runtime::new(),schema());
        let make=|name:&str,source:&str,of:&Generation| {
            let run=plane.begin_consuming(name,vec![Declaration {signal:name.into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),source.into(),Some(of.id()),None).unwrap();
            plane.commit(&run,&bundle(&schema,&[name],0)).unwrap();
            plane.seal(&run,json!({})).unwrap();
            run
        };
        let without=|signal:&str,source:&str|Some(Stale::Sourceless {signal:signal.into(),source:source.into()});
        let stale=||["level","shown"].map(|signal|plane.stale(signal));
        let camera=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let level=make("level","image",&camera);
        make("shown","level",&level);
        assert_eq!(stale(),[None,None]);
        plane.withdraw("camera").unwrap();
        assert_eq!(stale(),[without("level","image"),without("level","image")]);
        // Who follows it has nothing to make it of either; of what is to be made anew nothing is said.
        let follower=follow_newest(&plane,"image");
        follower.makes(["level".into()]);
        assert_eq!(stale(),[without("level","image"),without("level","image")]);
        let started=plane.starting(["image".into()]);
        assert_eq!((stale(),plane.standing("level")),([None,Some(Stale::Left {signal:"shown".into(),source:"level".into()})],Standing::Owed));
        drop(started);
        let camera=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let hand=taken(&follower);
        let level=make("level","image",&camera);
        drop(hand);
        make("shown","level",&level);
        assert_eq!(stale(),[None,None]);
        // Its maker is given another source, which is not there yet.
        drop(follower);
        let other=follow_newest(&plane,"other");
        other.makes(["level".into()]);
        assert_eq!(stale(),[without("level","other"),without("level","other")]);
        // Of what does not stand itself there is nothing to say.
        plane.withdraw("shown").unwrap();
        assert_eq!(plane.stale("shown"),None);
    }

    /// Signals can come to be made of each other, by a panel between them given another: what stands of them is told all the same.
    #[test]
    fn signals_made_of_each_other_stand_too() {
        let (plane,schema)=(Runtime::new(),schema());
        let followers=[("b","a"),("a","b")].map(|(of,made)| {
            let follower=plane.follow(of,false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
            follower.makes([made.into()]);
            follower
        });
        assert_eq!(plane.standing("a"),Standing::Settled);
        run_of(&plane,&schema,"a",&["a"],0..1,true);
        assert_eq!((plane.standing("b"),plane.stale("b")),(Standing::Owed,None));
        assert!(plane.awaited("b").is_some());
        drop(followers);
        assert_eq!(plane.standing("b"),Standing::Settled);
    }

    /// The newest of a signal, as somebody has seen it.
    fn seen(plane:&Runtime,signal:&str) -> Option<Seen> {
        let run=plane.signals().into_iter().find(|held|&*held.signal==signal && held.published)?.generation;
        Some(plane.read_latest(&run,signal).unwrap().seen())
    }

    /// Who reads a signal lacks nothing once it has seen what stood of it when it asked, and something of a run that was to
    /// publish it then.
    #[test]
    fn who_has_not_seen_what_there_was_is_behind() {
        let (plane,schema)=(Runtime::new(),schema());
        let now=||(seen(&plane,"image"),plane.moment("image"));
        let behind=|seen:&Option<Seen>,then:&Moment|plane.behind("image",seen.as_ref(),then);
        let (none,never)=now();
        assert!(!behind(&none,&never),"there is no such signal");
        let run=run_of(&plane,&schema,"camera",&["image"],0..0,false);
        let (_,begun)=now();
        assert!(behind(&none,&begun),"what it is to publish is owed");
        plane.commit(&run,&bundle(&schema,&["image"],0)).unwrap();
        let (first,one)=now();
        assert_eq!([behind(&none,&one),behind(&first,&one),behind(&first,&begun),behind(&first,&never)],[true,false,false,false]);
        plane.commit(&run,&bundle(&schema,&["image"],1)).unwrap();
        let (second,two)=now();
        plane.commit(&run,&bundle(&schema,&["image"],2)).unwrap();
        assert_eq!([behind(&first,&one),behind(&first,&two),behind(&second,&two)],[false,true,false]);
        plane.seal(&run,json!({})).unwrap();
        assert_eq!([behind(&first,&two),behind(&second,&two),behind(&now().0,&two)],[true,false,false]);
        // The next run has begun: who asks now is owed its first; who had asked has what stood then, or that.
        let last=seen(&plane,"image");
        let next=run_of(&plane,&schema,"camera",&["image"],0..0,false);
        let (_,again)=now();
        let asked=[&two,&again];
        assert_eq!(asked.map(|then|behind(&last,then)),[false,true]);
        assert_eq!(asked.map(|then|behind(&first,then)),[true;2]);
        plane.commit(&next,&bundle(&schema,&["image"],0)).unwrap();
        assert_eq!(asked.map(|then|behind(&last,then)),[false,true]);
        assert_eq!(asked.map(|then|behind(&now().0,then)),[false;2],"nobody is given what the run before had");
    }

    /// Of who goes through a signal's runs one after the other, the numbers of the one it is at say whether that is of all
    /// there was as somebody asked, whether one that is comes, or whether what was owed came to nothing: whenever that is
    /// looked at, and also where the run that was asked for has yet to be started.
    #[test]
    fn the_run_somebody_is_at_says_whether_it_is_of_all_there_was() {
        let (plane,schema)=(Runtime::new(),schema());
        let image:Arc<str>="image".into();
        let (names,why)=([image.clone()],[(image.clone(),"it is not drawn".to_owned())]);
        let known=Outlook::default();
        let (asked,held)=(Outlook {asked:&names,..known},Outlook {asked:&names,held:&why,..known});
        let expose=|shots:u64,end:bool|run_of(&plane,&schema,"camera",&["image"],0..shots,end);
        let reach=|at:Option<&Generation>,then:&Moment,outlook:Outlook|
            plane.reach("image",at.map(|run|plane.whole("image",run.id())).as_ref(),then,outlook);
        let never=plane.moment("image");
        assert_eq!([known,asked].map(|outlook|reach(None,&never,outlook)),[Reach::Nothing,Reach::Behind]);
        // At rest, what stands is what there is; who has yet to go through it does.
        let first=expose(2,true);
        let rest=plane.moment("image");
        assert_eq!([None,Some(&first)].map(|at|reach(at,&rest,known)),[Reach::Behind,Reach::All]);
        // Its start was accepted: the run before is not of that, whether it has begun, is refused, or is held up.
        let then=plane.moment_while("image",asked);
        assert_eq!([asked,held,known].map(|outlook|reach(Some(&first),&then,outlook)),[Reach::Behind,Reach::Nothing,Reach::Nothing]);
        let starting=plane.starting([image.clone()]);
        assert_eq!(reach(Some(&first),&then,known),Reach::Behind);
        let next=expose(0,false);
        drop(starting);
        assert_eq!(reach(Some(&first),&then,known),Reach::Behind);
        plane.commit(&next,&bundle(&schema,&["image"],0)).unwrap();
        assert_eq!([&first,&next].map(|at|reach(Some(at),&then,known)),[Reach::Behind,Reach::All]);
        // Who asked before that start is served by the run it had, and by any since.
        assert_eq!([&first,&next].map(|at|reach(Some(at),&rest,known)),[Reach::All,Reach::All]);
        plane.seal(&next,json!({})).unwrap();
        assert_eq!([&first,&next].map(|at|reach(Some(at),&then,known)),[Reach::Behind,Reach::All]);
        // One that begins and ends with nothing makes nobody a run: also for who asks once it is over.
        let then=plane.moment_while("image",asked);
        expose(0,true);
        assert_eq!([&then,&plane.moment("image")].map(|then|reach(Some(&next),then,known)),[Reach::Nothing;2]);
        let last=expose(1,true);
        assert_eq!([&next,&last].map(|at|reach(Some(at),&then,known)),[Reach::Behind,Reach::All]);
    }

    /// Of what is made of a signal that is acquired again and again, who asks waits for what is made of the runs there were,
    /// to its end, however far behind that is; for none that was started since. Nor is it given what was made before that
    /// was asked for anew.
    #[test]
    fn what_was_started_since_is_not_waited_for() {
        let (plane,schema)=(Runtime::new(),schema());
        let process=|| {
            let follower=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
            follower.makes(["occupied".into()]);
            follower
        };
        let expose=||run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let make=|follower:&Follower,of:&Generation| {
            let run=plane.begin_consuming("occupancy",vec![Declaration {signal:"occupied".into(),schema:schema.clone(),storage:Storage::Latest}],
                json!({}),"image".into(),Some(of.id()),Some(follower.ticket())).unwrap();
            plane.commit(&run,&bundle(&schema,&["occupied"],0)).unwrap();
            run
        };
        let behind=|then:&Moment|plane.behind("occupied",seen(&plane,"occupied").as_ref(),then);
        let follower=process();
        let runs:Vec<_>=(0..3).map(|_|expose()).collect();
        let then=plane.moment("occupied");
        assert!(behind(&then));
        let late=expose();
        for (step,run) in runs.iter().enumerate() {
            let taken=taken(&follower);
            let made=make(&follower,run);
            assert!(behind(&then),"the runs before that one, and that one until it is over");
            plane.seal(&made,json!({})).unwrap();
            assert_eq!((behind(&then),plane.standing("occupied")),(step<2,Standing::Owed));
            drop(taken);
        }
        let hand=taken(&follower);
        let made=make(&follower,&late);
        assert_eq!((behind(&then),behind(&plane.moment("occupied")),plane.standing("occupied")),(false,true,Standing::Closing),
            "what is of a run started since does, from its first on; who asks now waits for its last");
        plane.seal(&made,json!({})).unwrap();
        drop(hand);
        assert_eq!((behind(&plane.moment("occupied")),plane.standing("occupied")),(false,Standing::Settled));
        // Its processor is started anew on the run that stands, and while it has that in hand the camera again.
        drop(follower);
        let started=plane.starting(["occupied".into()]);
        let follower=process();
        let then=plane.moment("occupied");
        assert!(behind(&then));
        let hand=taken(&follower);
        let next=expose();
        let made=make(&follower,&late);
        drop(started);
        assert!(behind(&then));
        plane.seal(&made,json!({})).unwrap();
        drop(hand);
        assert_eq!((behind(&then),plane.standing("occupied")),(false,Standing::Owed));
        // A panel's region, given another shape as the camera goes on: the old one is what nobody asks for.
        let derive=|of:&Generation| {
            let read=plane.read_latest(of,"image").unwrap();
            let made=plane.begin_derived("roi",vec![Declaration {signal:"roi".into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),read.key(),None).unwrap();
            plane.commit(&made,&Bundle {parents:vec![read],..bundle(&schema,&["roi"],0)}).unwrap();
            made
        };
        let old=derive(&next);
        let (held,then)=(seen(&plane,"roi"),plane.moment("roi"));
        plane.outdated(&old).unwrap();
        let other=plane.moment("roi");
        let last=expose();
        assert_eq!([&then,&other].map(|then|plane.behind("roi",held.as_ref(),then)),[false,true]);
        derive(&last);
        assert!(!plane.behind("roi",seen(&plane,"roi").as_ref(),&other));
    }

    /// While the camera is started and has given nothing, what a processor started meanwhile makes of the run before is of
    /// before: who asks is behind until the camera's next is made something of, or is over with nothing.
    #[test]
    fn what_is_made_of_the_run_before_the_one_starting_is_of_before() {
        let (plane,schema)=(Runtime::new(),schema());
        let make=|follower:&Follower,of:&Generation| {
            let hand=taken(follower);
            let run=plane.begin_consuming("occupancy",vec![Declaration {signal:"occupied".into(),schema:schema.clone(),storage:Storage::Latest}],
                json!({}),"image".into(),Some(of.id()),Some(follower.ticket())).unwrap();
            plane.commit(&run,&bundle(&schema,&["occupied"],0)).unwrap();
            plane.seal(&run,json!({})).unwrap();
            drop(hand);
        };
        let behind=|then:&Moment|plane.behind("occupied",seen(&plane,"occupied").as_ref(),then);
        let expose=||run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let before=expose();
        let started=plane.starting(["image".into()]);
        let follower=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
        follower.makes(["occupied".into()]);
        make(&follower,&before);
        let then=plane.moment("occupied");
        assert!(behind(&then));
        let next=expose();
        drop(started);
        assert!(behind(&then));
        make(&follower,&next);
        assert!(!behind(&then));
        let started=plane.starting(["image".into()]);
        let then=plane.moment("occupied");
        assert!(behind(&then));
        drop(started);
        assert!(!behind(&then));
    }

    /// What is made only as its panel draws is told, by whatever steps something is made of it; while that draws nothing,
    /// what is made of what stands of it is the last.
    #[test]
    fn what_a_panel_makes_as_it_draws_is_told() {
        let (plane,schema)=(Runtime::new(),schema());
        let region=follow_newest(&plane,"image");
        let derive=|name:&str,follower:Option<&Follower>| {
            let run=plane.signals().into_iter().find(|held|&*held.signal=="image").unwrap().generation;
            let read=plane.read_latest(&run,"image").unwrap();
            let made=plane.begin_derived(name,vec![Declaration {signal:name.into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),read.key(),follower.map(Follower::ticket)).unwrap();
            plane.commit(&made,&Bundle {parents:vec![read],..bundle(&schema,&[name],0)}).unwrap();
            made
        };
        run_of(&plane,&schema,"camera",&["image"],0..1,true);
        derive("roi",Some(&region));
        let fit=derive("fit",None);
        let processor=plane.follow("fit",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
        processor.makes(["kept".into()]);
        let taken=taken(&processor);
        let made=plane.begin_consuming("keep",vec![Declaration {signal:"kept".into(),schema:schema.clone(),storage:Storage::Latest}],
            json!({}),"fit".into(),Some(fit.id()),Some(processor.ticket())).unwrap();
        plane.commit(&made,&bundle(&schema,&["kept"],0)).unwrap();
        let drawn=||["image","roi","fit","kept"].map(|signal|plane.drawn(signal,&[]).iter().map(|of|of.to_string()).collect::<Vec<_>>());
        assert_eq!(drawn(),[vec![],vec![],vec!["fit".to_owned()],vec!["fit".to_owned()]]);
        run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let held:Vec<_>=plane.drawn("kept",&[]).into_iter().map(|of|(of,"nothing is drawn".to_owned())).collect();
        let still=Outlook {held:&held,..Outlook::default()};
        assert_eq!((plane.standing("kept"),plane.standing_while("kept",still)),(Standing::Owed,Standing::Closing),"it is still at what stands");
        plane.seal(&made,json!({})).unwrap();
        drop(taken);
        assert_eq!((plane.standing("kept"),plane.standing_while("kept",still)),(Standing::Owed,Standing::Settled));
        drop(region);
        assert_eq!(drawn()[1],["roi"],"nobody takes the runs of its source for it any more");
    }

    /// What a panel has never made comes of what that shows, and so does what is made of it: while there is more of that to
    /// come, and it is drawn. Once it was made, it is known who makes it, and of what.
    #[test]
    fn what_a_panel_has_yet_to_make_comes_with_what_it_shows() {
        let (plane,schema)=(Runtime::new(),schema());
        let (made,held)=([("roi".into(),"image".into())],[("roi".into(),"the board is paused".to_owned())]);
        let [told,paused]=[&[][..],&held[..]].map(|held|Outlook {made:&made,held,asked:&[]});
        let processor=follow_newest(&plane,"roi");
        processor.makes(["kept".into()]);
        let stands=|outlook|["roi","kept"].map(|signal|plane.standing_while(signal,outlook));
        let drawn=|made|["image","roi","kept"].map(|signal|plane.drawn(signal,made).iter().map(|of|of.to_string()).collect::<Vec<_>>());
        assert_eq!((stands(told),drawn(&made),drawn(&[])),([Standing::Settled;2],[vec![],vec!["roi".to_owned()],vec!["roi".to_owned()]],[vec![],vec![],vec![]]));
        let camera=run_of(&plane,&schema,"camera",&["image"],0..1,false);
        assert_eq!([told,paused,Outlook::default()].map(stands),[[Standing::Owed;2],[Standing::Settled;2],[Standing::Settled;2]]);
        let shown=plane.read_latest(&camera,"image").unwrap();
        let roi=plane.begin_derived("panel/roi",vec![Declaration {signal:"roi".into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),shown.key(),None).unwrap();
        plane.commit(&roi,&Bundle {parents:vec![shown],..bundle(&schema,&["roi"],0)}).unwrap();
        assert_eq!((stands(told),stands(Outlook::default())),([Standing::Open,Standing::Owed],[Standing::Open,Standing::Owed]));
    }

    /// What a processor makes is not its last while the follower that hands it the runs of its source has another for it.
    #[test]
    fn a_processor_with_another_run_to_take_has_more_to_make() {
        let (plane,schema)=(Runtime::new(),schema());
        let follower=plane.follow("image",false,ReadMode::Event,DeliveryPolicy::Follow,Start::Current).unwrap();
        follower.makes(["occupied".into(),"counts".into()]);
        let judge=|camera:&Generation| {
            let run=plane.begin_consuming("occupancy",vec![Declaration {signal:"occupied".into(),schema:schema.clone(),storage:Storage::Latest}],
                json!({}),"image".into(),Some(camera.id()),Some(follower.ticket())).unwrap();
            let taken=follower.next(Duration::ZERO).unwrap().unwrap();
            assert_eq!(plane.standing("occupied"),Standing::Owed);
            assert_eq!(plane.standing("counts"),Standing::Settled,"this run makes none");
            plane.commit(&run,&bundle(&schema,&["occupied"],0)).unwrap();
            plane.seal(&run,json!({})).unwrap();
            taken
        };
        let first=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        let taken=judge(&first);
        assert_eq!(plane.standing("occupied"),Standing::Settled,"its run is over, though it has not let go of that one yet");
        drop(taken);
        assert_eq!(plane.standing("occupied"),Standing::Settled);
        let next=run_of(&plane,&schema,"camera",&["image"],0..1,true);
        assert_eq!((plane.standing("image"),plane.standing("occupied")),(Standing::Settled,Standing::Owed));
        drop(judge(&next));
        assert_eq!(plane.standing("occupied"),Standing::Settled);
    }

    /// What a panel derives of a signal leaves with it, by whatever steps: the producer withdrawn, or started again
    /// without that output. A result of it on its way then is told so, as when its source only began anew.
    #[test]
    fn what_is_derived_leaves_with_its_source() {
        let (plane,schema)=(Runtime::new(),schema());
        let derive=|owner:&str,source:&Generation,signal:&str| {
            let read=plane.read_latest(source,signal).unwrap();
            let made=plane.begin_derived(owner,vec![Declaration {signal:owner.into(),schema:schema.clone(),storage:Storage::Latest}],json!({}),read.key(),None).unwrap();
            plane.commit(&made,&Bundle {parents:vec![read],..bundle(&schema,&[owner],0)}).unwrap();
            made
        };
        let stand=|| {let mut names=plane.signals().into_iter().map(|item|item.signal.to_string()).collect::<Vec<_>>();names.sort();names};
        for again in [false,true] {
            let camera=run_of(&plane,&schema,"camera",&["image","counts"],0..1,true);
            let shot=plane.read_latest(&camera,"image").unwrap();
            let roi=derive("roi",&camera,"image");
            derive("nested",&roi,"roi");
            derive("mean",&camera,"counts");
            let answer=|made:&Generation,name:&str|plane.commit(made,&Bundle {parents:vec![shot.clone()],..bundle(&schema,&[name],1)}).map(|_|());
            // One its owner took back is not known, however its source stands.
            let own=derive("own",&camera,"image");
            plane.retire(&own).unwrap();
            assert_eq!(answer(&own,"own"),Err(RuntimeError::UnknownGeneration));
            // What a processor made of it is its own: it stays.
            let processor=plane.begin_consuming("occupancy",vec![Declaration {signal:"occupied".into(),schema:schema.clone(),storage:Storage::Latest}],
                json!({}),"image".into(),Some(camera.id()),None).unwrap();
            assert_eq!(stand(),["counts","image","mean","nested","occupied","roi"]);
            if again {
                run_of(&plane,&schema,"camera",&["counts"],0..1,true);
                assert_eq!(stand(),["counts","mean","occupied"]);
            } else {
                plane.retire(&camera).unwrap();
                assert_eq!(stand(),["occupied"]);
            }
            assert_eq!(answer(&roi,"roi"),Err(RuntimeError::SourceSuperseded));
            plane.retire(&processor).unwrap();
        }
    }

    /// A finite schema of `points` placements of the test event.
    fn finite(schema:&Arc<DatasetSchema>,points:usize) -> Arc<DatasetSchema> {
        let axis=Axis::new("scan".into(),"scan".into(),"coordinate".into(),Coordinates::Index {origin:0,len:points},None,None,None,None).unwrap();
        DatasetSchema::new(schema.domain(DomainRole::Repeat).clone(),Domain::dense(vec![points],vec![axis]).unwrap(),
            schema.domain(DomainRole::Cell).clone(),schema.value().clone()).unwrap()
    }
    fn placed(schema:&Arc<DatasetSchema>,signals:&[&str],ordinal:u64) -> Bundle {
        let mut bundle=bundle(schema,signals,ordinal);
        for input in &mut bundle.inputs {if let Input::Event {origin,..}=input {*origin=Some([0,ordinal as usize]);}}
        bundle
    }

    #[test]
    fn a_processor_is_its_sources_member_while_it_follows_it() {
        // A processor that follows its source is a member of its group from its begin,
        // whatever its own or its source's run state: while it has no result of the
        // source's newest shots -- not begun on the new run, not published, still taking a
        // replaced run's queue -- the board keeps the last shot both have; all flip together.
        // It leaves when nobody follows its source for it any more, or has that run of the source in
        // hand (it failed, it was stopped); its signals stay.
        let plane=Runtime::new();let schema=schema();
        let declaration=|name:&str|vec![Declaration {signal:name.into(),schema:schema.clone(),storage:Storage::Latest}];
        let of=|source:&Arc<Publication>,ordinal|Bundle {parents:vec![source.clone()],..bundle(&schema,&["occupied"],ordinal)};
        let frame=|camera:&Generation,ordinal|plane.commit(camera,&bundle(&schema,&["frames"],ordinal)).unwrap().publications[0].clone();
        let mut board=Front::default();
        let mut shown=|camera:&Generation,occupancy:&Generation| plane.read_coherent_views(&[(camera.clone(),"frames".into(),None),
            (occupancy.clone(),"occupied".into(),None)],&mut board).into_iter()
            .map(|read|read.map(|read|(read.shot_roots().iter().next().unwrap().0==camera.id(),read.key().ordinal.unwrap()))).collect::<Vec<_>>();
        let follower=follow_newest(&plane,"frames");
        let judge=|camera:&Generation|plane.begin_consuming("occupancy",declaration("occupied"),json!({}),"frames".into(),Some(camera.id()),Some(follower.ticket())).unwrap();
        let camera=plane.begin("camera",declaration("frames"),json!({})).unwrap();
        let shot0=frame(&camera,0);
        let in_hand=follower.next(Duration::ZERO).unwrap().unwrap();
        let occupancy=judge(&camera);
        plane.commit(&occupancy,&of(&shot0,0)).unwrap();
        let shot1=frame(&camera,1);
        assert_eq!(shown(&camera,&occupancy),[Ok((true,0)),Ok((true,0))]);
        // Failed while its source runs: its host lets go of that run, and the picture goes on.
        plane.seal(&occupancy,json!({"status":"failed"})).unwrap();
        drop(in_hand);
        assert_eq!(shown(&camera,&occupancy),[Ok((true,1)),Ok((true,0))]);
        // Begun again: no result yet, the picture keeps what it shows.
        let occupancy=judge(&camera);
        frame(&camera,2);
        assert_eq!(shown(&camera,&occupancy),[Ok((true,1)),Ok((true,0))]);
        plane.commit(&occupancy,&of(&shot1,1)).unwrap();
        assert_eq!(shown(&camera,&occupancy),[Ok((true,1)),Ok((true,1))]);
        // The camera starts again while the processor still takes the replaced run's queue,
        // completes, and begins on the new run: the last shot both have stays until it judges one.
        plane.seal(&camera,json!({})).unwrap();
        let old=camera;
        let camera=plane.begin("camera",declaration("frames"),json!({})).unwrap();
        let next0=frame(&camera,0);
        frame(&camera,1);
        assert_eq!(shown(&camera,&occupancy),[Ok((false,1)),Ok((false,1))]);
        plane.seal(&occupancy,json!({"status":"completed"})).unwrap();
        assert_eq!(shown(&camera,&occupancy),[Ok((false,1)),Ok((false,1))]);
        let occupancy=judge(&camera);
        assert_eq!(shown(&camera,&occupancy),[Ok((false,1)),Ok((false,1))]);
        plane.commit(&occupancy,&of(&next0,0)).unwrap();
        assert_eq!(shown(&camera,&occupancy),[Ok((true,0)),Ok((true,0))]);
        drop(old);
        // Completed, and no longer following its source: it holds no picture, and keeps its signals.
        plane.seal(&occupancy,json!({"status":"completed"})).unwrap();
        drop(follower);
        frame(&camera,2);
        assert_eq!(shown(&camera,&occupancy),[Ok((true,2)),Ok((true,0))]);
        // Withdrawn (a removed node): its signals leave.
        plane.withdraw("occupancy").unwrap();
        assert!(plane.signals().iter().all(|signal|signal.signal.as_ref()!="occupied"));
        assert!(matches!(plane.withdraw("occupancy"),Err(RuntimeError::UnknownGeneration)));
    }

    #[test]
    fn an_exact_follower_counts_what_each_event_pins_not_its_runs_store() {
        // v2's follow queue counts each event's own arrays and what its lineage pins:
        // a finite run's prefix is its store's and a route's recent shots its own, so
        // a follower that keeps up never fails however long the run.
        let plane=Runtime::new();let schema=schema();
        let camera=plane.begin("camera",vec![Declaration {signal:"frames".into(),schema:finite(&schema,300),storage:Storage::Finite}],json!({})).unwrap();
        let occupancy=plane.begin_consuming("occupancy",vec![Declaration {signal:"occupied".into(),schema:schema.clone(),storage:Storage::Latest}],
            json!({}),"frames".into(),Some(camera.id()),None).unwrap();
        // One event pins 12 bytes; one judgement 24 (itself and its frame).
        let processor=plane.subscribe(&camera,vec!["frames".into()],DeliveryPolicy::Exact {max_events:4,max_referenced_bytes:12},Start::Next).unwrap();
        let survival=plane.subscribe(&occupancy,vec!["occupied".into()],DeliveryPolicy::Exact {max_events:4,max_referenced_bytes:24},Start::Next).unwrap();
        for ordinal in 0..300 {
            let frame=plane.commit(&camera,&placed(&schema,&["frames"],ordinal)).unwrap();
            plane.commit(&occupancy,&Bundle {parents:vec![frame.publications[0].clone()],..bundle(&schema,&["occupied"],ordinal)}).unwrap();
            assert!(processor.next(Duration::ZERO).unwrap().is_some() && survival.next(Duration::ZERO).unwrap().is_some(),"at {ordinal}");
        }
        // v2's bounds: 1024 events pending fail the follower, never the producer.
        let lagging=plane.subscribe(&occupancy,vec!["occupied".into()],DeliveryPolicy::Follow,Start::Next).unwrap();
        for ordinal in 300..1325 {plane.commit(&occupancy,&bundle(&schema,&["occupied"],ordinal)).unwrap();}
        assert!(matches!(lagging.next(Duration::ZERO),Err(RuntimeError::SubscriptionOverflow {events:1025,..})));
    }

    #[test]
    fn a_follower_joining_a_finite_run_takes_what_it_committed_first() {
        // v2 replays a live finite run's committed events, in order, to a processor
        // that starts mid-run, then its live ones: siblings of a commit together.
        let plane=Runtime::new();let schema=schema();
        let full=finite(&schema,10);
        let camera=plane.begin("camera",["a","b"].map(|name|Declaration {signal:name.into(),schema:full.clone(),storage:Storage::Finite}).into(),json!({})).unwrap();
        for ordinal in 0..5 {plane.commit(&camera,&placed(&schema,&["a","b"],ordinal)).unwrap();}
        let replay=plane.subscribe(&camera,vec!["a".into(),"b".into()],DeliveryPolicy::Follow,Start::Replay).unwrap();
        let current=plane.subscribe(&camera,vec!["a".into()],DeliveryPolicy::Follow,Start::Current).unwrap();
        plane.commit(&camera,&placed(&schema,&["a","b"],5)).unwrap();
        let taken=|subscription:&Subscription| std::iter::from_fn(||subscription.next(Duration::ZERO).unwrap()).map(|delivery| {
            assert!(delivery.reads.iter().all(|read|delivery.revision.is_none_or(|revision|read.key().revision==revision)));
            let AnyBuffer::U16(values)=delivery.publications[0].data().unwrap().values() else {panic!("dtype")};
            (delivery.publications.len(),delivery.publications[0].key().ordinal.unwrap(),u64::from(values.as_slice()[0]))
        }).collect::<Vec<_>>();
        assert_eq!(taken(&replay),(0..6).map(|ordinal|(2,ordinal,ordinal)).collect::<Vec<_>>());
        assert_eq!(taken(&current),[(1,4,4),(1,5,5)]);
    }

    #[test]
    fn a_board_never_goes_back_to_an_older_shot_of_its_source() {
        // A processor started again mid-run replays its source's committed shots, and a
        // member that joins late starts at the shot it was asked on: the board keeps what it
        // showed (v2 leaves the last accepted picture) until the group has caught up.
        let plane=Runtime::new();let schema=schema();
        let declaration=|name:&str|vec![Declaration {signal:name.into(),schema:schema.clone(),storage:Storage::Latest}];
        let camera=plane.begin("camera",declaration("frames"),json!({})).unwrap();
        let shots:Vec<_>=(0..4).map(|ordinal|plane.commit(&camera,&bundle(&schema,&["frames"],ordinal)).unwrap().publications[0].clone()).collect();
        let judge=|run:&Generation,ordinal:usize| {plane.commit(run,&Bundle {parents:vec![shots[ordinal].clone()],..bundle(&schema,&["occupied"],ordinal as u64)}).unwrap();};
        let shown=|board:&mut Front,occupancy:&Generation| plane.read_coherent_views(&[(camera.clone(),"frames".into(),None),
            (occupancy.clone(),"occupied".into(),None)],board).into_iter().map(|read|read.ok().map(|read|read.key().ordinal.unwrap())).collect::<Vec<_>>();
        let occupancy=plane.begin_consuming("occupancy",declaration("occupied"),json!({}),"frames".into(),Some(camera.id()),None).unwrap();
        judge(&occupancy,3);
        let mut board=Front::default();
        assert_eq!(shown(&mut board,&occupancy),[Some(3),Some(3)]);
        plane.retire(&occupancy).unwrap();
        let occupancy=plane.begin_consuming("occupancy",declaration("occupied"),json!({}),"frames".into(),Some(camera.id()),None).unwrap();
        // Behind what the board shows, the replay shows nothing new: the board keeps shot 3
        // with the judgement it had of it.
        for ordinal in 0..3 {
            judge(&occupancy,ordinal);
            assert_eq!(shown(&mut board,&occupancy),[Some(3),Some(3)],"replaying shot {ordinal}");
        }
        judge(&occupancy,3);
        assert_eq!(shown(&mut board,&occupancy),[Some(3),Some(3)]);
        // A board that never showed shot 3 shows the replay as it comes.
        let occupancy=plane.begin_consuming("survival",vec![Declaration {signal:"survival".into(),schema:schema.clone(),storage:Storage::Latest}],
            json!({}),"frames".into(),Some(camera.id()),None).unwrap();
        plane.commit(&occupancy,&Bundle {parents:vec![shots[1].clone()],..bundle(&schema,&["survival"],1)}).unwrap();
        let fresh=plane.read_coherent_views(&[(camera.clone(),"frames".into(),None),(occupancy,"survival".into(),None)],&mut Front::default());
        assert!(fresh.iter().all(|read|read.as_ref().unwrap().key().ordinal==Some(1)));
    }

    /// Only what is made of the same signals is older or newer. A region taken from the camera's picture to a judgement
    /// of the run before is another thing: both are shown, and nothing before them again.
    #[test]
    fn a_region_begun_anew_on_another_signal_is_no_older_one() {
        let (plane,schema)=(Runtime::new(),schema());
        let one=|name:&str|vec![Declaration {signal:name.into(),schema:schema.clone(),storage:Storage::Latest}];
        // Occupancy judged both shots of the camera's first run, and follows it no more.
        let camera=run_of(&plane,&schema,"camera",&["frames"],0..0,false);
        let occupancy=plane.begin_consuming("occupancy",one("occupied"),json!({}),"frames".into(),Some(camera.id()),None).unwrap();
        let judged:Vec<_>=(0..2).map(|ordinal| {
            let shot=plane.commit(&camera,&bundle(&schema,&["frames"],ordinal)).unwrap().publications[0].clone();
            plane.commit(&occupancy,&Bundle {parents:vec![shot],..bundle(&schema,&["occupied"],ordinal)}).unwrap().publications[0].clone()
        }).collect();
        for run in [&camera,&occupancy] {plane.seal(run,json!({})).unwrap();}
        let next=run_of(&plane,&schema,"camera",&["frames"],0..1,false);
        let shot=plane.read_latest(&next,"frames").unwrap();
        // The panel's region, begun anew at each read of what its panel is bound to.
        let mut last:Option<(Generation,Follower)>=None;
        let mut region=|of:&Arc<Publication>| {
            if let Some((run,_))=last.take() {plane.seal(&run,json!({})).unwrap();}
            let follower=follow_newest(&plane,&of.key().signal);
            let roi=plane.begin_derived("panel-1/roi",one("roi"),json!({}),of.key(),Some(follower.ticket())).unwrap();
            plane.commit(&roi,&Bundle {parents:vec![of.clone()],..bundle(&schema,&["roi"],of.key().ordinal.unwrap())}).unwrap();
            last=Some((roi.clone(),follower));
            roi
        };
        let mut board=Front::default();
        let mut shown=|source:&Generation,signal:&str,roi:Generation| plane.read_coherent_views(&[(source.clone(),signal.into(),None),(roi,"roi".into(),None)],&mut board)
            .into_iter().map(|read|read.ok().map(|read|*read.shot_roots().iter().next().unwrap())).collect::<Vec<_>>();
        let at=|run:&Generation,ordinal:u64|vec![Some((run.id(),ordinal+1));2];
        assert_eq!(shown(&next,"frames",region(&shot)),at(&next,0));
        assert_eq!(shown(&occupancy,"occupied",region(&judged[1])),at(&camera,1));
        assert_eq!(shown(&occupancy,"occupied",region(&judged[0])),at(&camera,1),"of the same signals it does not go back");
        assert_eq!(shown(&next,"frames",region(&shot)),at(&next,0));
    }

    /// Of a source's outputs a processor names one as the parent of a result, whichever came to it first. That says nothing
    /// of what the result is made of: started again, what it replays is still older than what the board shows.
    #[test]
    fn a_replay_is_older_whichever_output_of_its_source_it_names() {
        let (plane,schema)=(Runtime::new(),schema());
        let outputs=["kept","survived"];
        let source=run_of(&plane,&schema,"occupancy",&outputs,0..0,false);
        let shots:Vec<_>=(0..3).map(|ordinal|plane.commit(&source,&bundle(&schema,&outputs,ordinal)).unwrap().publications.clone()).collect();
        let begin=||plane.begin_consuming("derive",vec![Declaration {signal:"rate".into(),schema:schema.clone(),storage:Storage::Latest}],
            json!({}),"kept".into(),Some(source.id()),None).unwrap();
        let mut board=Front::default();
        let mut answered=|run:&Generation,ordinal:usize,named:usize| {
            plane.commit(run,&Bundle {parents:vec![shots[ordinal][named].clone()],..bundle(&schema,&["rate"],ordinal as u64)}).unwrap();
            plane.read_coherent_views(&[(source.clone(),"survived".into(),None),(run.clone(),"rate".into(),None)],&mut board)
                .into_iter().map(|read|read.ok().and_then(|read|read.key().ordinal)).collect::<Vec<_>>()
        };
        let run=begin();
        assert_eq!(answered(&run,2,0),[Some(2);2]);
        plane.retire(&run).unwrap();
        let run=begin();
        for ordinal in 0..3 {assert_eq!(answered(&run,ordinal,1),[Some(2);2],"replaying shot {ordinal}");}
    }

    /// v2's stamped history: the shot time is an alternative coordinate of the
    /// source index, holes get unique ordered times, and a waveform's sample
    /// time continues across the window from each shot's own time.
    #[test]
    fn stamped_window_carries_shot_time_and_sample_time_origins() {
        let stamped = |schema: &Arc<DatasetSchema>, ordinal: u64, time: Option<f64>| Bundle { inputs: vec![Input::Event {
            signal: if schema.domain(DomainRole::Point).size() == 1 { "value".into() } else { "wave".into() }, ordinal, data: DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![ordinal as u16; schema.value_len()]).into(),
            Validity::Uniform(true), None).unwrap(), origin: None, shot_time: time }], metadata: json!({}), parents: vec![] };
        let plane = Runtime::new(); let schema = schema();
        let generation = plane.begin("source", vec![Declaration {signal:"value".into(),schema:schema.clone(),storage:Storage::Latest}],json!({})).unwrap();
        let _history = plane.retain_history(&generation,"value",4).unwrap();
        plane.commit(&generation,&stamped(&schema,0,Some(1.5))).unwrap();
        // A later shot is later in time, and a stamped signal stamps every shot.
        assert!(matches!(plane.commit(&generation,&stamped(&schema,1,Some(1.5))),Err(RuntimeError::OutOfOrder(_))));
        assert!(matches!(plane.commit(&generation,&stamped(&schema,1,None)),Err(RuntimeError::InvalidLayout(_))));
        plane.commit(&generation,&stamped(&schema,2,Some(2.5))).unwrap(); // ordinal 1 is a hole
        let window = plane.read_window(&generation,"value",4).unwrap();
        let point = window.schema.domain(DomainRole::Point);
        let index = point.axes().iter().find(|axis| axis.role() == "primary-index").unwrap();
        let time = point.axes().iter().find(|axis| axis.role() == "shot-time").unwrap();
        assert_eq!((time.name(), time.unit(), time.coordinate_of()), ("shot time", Some("s"), Some(index.id())));
        let times: Vec<f64> = (0..4).map(|i| match time.coordinate(i) { Some(Coordinate::Real(t)) => t, _ => panic!() }).collect();
        assert_eq!(&times[1..], &[1.5, 2.0, 2.5]);
        assert!(times[0] < 1.5 && times[0] == 1.5_f64.next_down());
        assert!(Arc::ptr_eq(&plane.window_schema(&generation,"value",4).unwrap(), &window.schema));
        // A result cut from the window keeps its generation while only its coordinates move.
        plane.commit(&generation,&stamped(&schema,3,Some(3.0))).unwrap();
        let moved = plane.read_window(&generation,"value",4).unwrap().schema.clone();
        assert!(*moved != *window.schema && window.schema.holds(&moved) && !window.schema.holds(&schema));
        let cut = |schema: &Arc<DatasetSchema>, ordinal| Bundle { inputs: vec![Input::Event { signal: "cut".into(), ordinal,
            data: DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![0u16; schema.value_len()]).into(), Validity::Uniform(true), None).unwrap(),
            origin: None, shot_time: None }], metadata: json!({}), parents: vec![] };
        let region = plane.begin("region", vec![Declaration {signal:"cut".into(),schema:window.schema.clone(),storage:Storage::Latest}],json!({})).unwrap();
        plane.commit(&region,&cut(&moved,0)).unwrap();
        assert!(Arc::ptr_eq(plane.read_latest(&region,"cut").unwrap().data().unwrap().schema(), &moved), "the event keeps its own coordinates");
        assert!(matches!(plane.commit(&region,&cut(&schema,1)),Err(RuntimeError::SchemaChanged(_))));
        // An unstamped signal's window keeps its one cached index-only schema.
        let plain = plane.begin("plain", vec![Declaration {signal:"plain".into(),schema:schema.clone(),storage:Storage::Latest}],json!({})).unwrap();
        plane.commit(&plain,&bundle(&schema,&["plain"],0)).unwrap();
        let read = plane.read_window(&plain,"plain",1).unwrap();
        assert!(read.schema.domain(DomainRole::Point).axes().iter().all(|axis| axis.role() != "shot-time"));

        // A continuous waveform: its sample time starts at each shot's time.
        let singleton = Domain::new(vec![1], vec![], vec![]).unwrap();
        let samples = Axis::new("sample".into(), "sample time".into(), "sample-time".into(),
            Coordinates::Numeric(OwnedBuffer::from_vec(vec![0.0, 1.0, 2.0]).into()), Some("ms".into()), None, None, None).unwrap();
        let wave = DatasetSchema::new(singleton.clone(), Domain::dense(vec![3], vec![samples]).unwrap(), singleton,
            ValueSchema::new(DType::U16, None, None, ValidityContract::Value).unwrap()).unwrap();
        let waves = plane.begin("wave", vec![Declaration {signal:"wave".into(),schema:wave.clone(),storage:Storage::Latest}],json!({})).unwrap();
        let _held = plane.retain_history(&waves,"wave",2).unwrap();
        plane.commit(&waves,&stamped(&wave,0,Some(0.25))).unwrap();
        plane.commit(&waves,&stamped(&wave,1,Some(0.5))).unwrap();
        let window = plane.read_window(&waves,"wave",2).unwrap();
        let point = window.schema.domain(DomainRole::Point);
        let sample = point.axis("sample").unwrap();
        let coordinates: Vec<f64> = (0..sample.len()).map(|i| match sample.coordinate(i) { Some(Coordinate::Real(t)) => t, _ => panic!() }).collect();
        assert_eq!(coordinates, vec![250.0, 251.0, 252.0, 500.0, 501.0, 502.0]);
        assert_eq!(sample.unit(), Some("ms"));
        assert_eq!((0..6).map(|row| point.mapping("sample").unwrap().code(row).unwrap()).collect::<Vec<_>>(), (0..6).collect::<Vec<_>>());
    }
}
impl Drop for Subscription {
    fn drop(&mut self) {
        let Some(inner) = self.inner.upgrade() else { return };
        let mut garbage = Garbage::default();
        detach(&mut inner.state.lock().unwrap(), self.ticket, &mut garbage);
        drop(garbage); // Large buffers are released outside the state lock.
    }
}
