//! The solve's threads (`FINAL_8state_pipeline.md` §2.11): as many workers as the machine has compute cores, by the
//! cores the system reports, no mask written in -- in one pool for the trajectories and one for the rest of the
//! parallel work (below).
//!
//! - **Which cores**: those under a cache of the deepest level the machine has (its last-level cache). On a hybrid
//!   processor the performance and efficiency cores share it and the low-power cores sit outside it: measured here
//!   (Core Ultra 7 265H, 6 + 8 + 2 cores, one L3 over logical processors 0–13), 14 workers are 1.3–1.8 times faster
//!   than the 6 performance cores alone; 14 and 16 cannot be told apart (GAP §10's interleaved rounds, 12–16; the
//!   release tree, PGC3D three pairs and tilt2 two, 14 against 16 -- FINAL §2.11's correction of GAP §4's first pass,
//!   which had 16 slower): leaving the low-power cores out neither gains nor loses measurably; the rule is the
//!   last-level cache's. Where every core is under such a cache (a processor of one kind, or several dies each with
//!   its own) every core counts.
//! - **Where the system cannot say** (the call fails, or names no core), every logical processor counts
//!   (`std::thread::available_parallelism`).
//!
//! The count changes no result: the runs are bit for bit the same whatever the threads (`solve`'s guarantee).
//!
//! **Who gets the cores** (a batch's points in their order, `solve_batch`; a single solve is a batch of one):
//! - A point's pipeline runs on its own lane thread, outside the pools. It enters them only where it works in
//!   parallel -- its trajectories (`queue`, on `pool`), its other parallel stretches, its sections (`par`, on the
//!   section pool) --, and waits there by blocking: a waiting pipeline never takes up another point's work, as a pool
//!   thread waiting inside a pool would (rayon's waits run whatever job they find, a whole other point's included).
//! - Each point has a place on the batch's board (`Board`): its trajectories not yet taken, and the threads it holds
//!   -- its takers under way, its pipeline's own thread while it works.
//! - A point's trajectories are taken by its takers (`queue`), as many as its room: none while a point before it has
//!   a trajectory not yet taken; else the workers less the threads the points before it hold. A taker ends where its
//!   point holds more than its room (one for each too many), and its point's thread starts a fresh one where there is
//!   room again. A point's trajectories thus take every core its forerunners leave -- their serial stretches, their
//!   sections, the tails of their runs -- and give it back within one trajectory a thread.
//! - A point's sections wait for its turn as its trajectories do (no point before it with a trajectory not yet
//!   taken), then run on the section pool, whose threads stand above the normal priority: a section takes the cores
//!   it uses from the trajectories at once, and the trajectories keep the rest. A section never waits for a
//!   trajectory -- as it would in the trajectories' own pool, whose waits run any job they find, a later point's
//!   trajectory included (measured: a 6-point batch's sections 18 times their time alone, the batch a third slower
//!   than the points side by side).
//!
//! None of this changes a result: which thread runs a trajectory and when changes nothing of it, each lands by its
//! place, and the work is summed in the numbers' order.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// The solve's pool, made at its first use with `workers()` threads: its trajectories (`queue`) and whatever runs
/// in parallel inside one.
pub(crate) fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers())
            .thread_name(|i| format!("motion-solve-{i}"))
            .build()
            .expect("the solve's thread pool")
    })
}

/// The pool of the pipelines' sections (`par`, module documentation), made at its first use with `workers()`
/// threads, each above the normal priority: a section takes the cores it uses from the trajectories at once.
fn sections() -> &'static rayon::ThreadPool {
    static SECTIONS: OnceLock<rayon::ThreadPool> = OnceLock::new();
    SECTIONS.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers())
            .thread_name(|i| format!("motion-solve-section-{i}"))
            .start_handler(|_| above_normal())
            .build()
            .expect("the solve's section pool")
    })
}

/// This thread above the normal priority (Windows' THREAD_PRIORITY_ABOVE_NORMAL); elsewhere as it is (raising a
/// thread needs a right a user does not have).
#[cfg(windows)]
fn above_normal() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    }
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
    // SAFETY: the current thread's pseudo handle, a priority the call knows.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
}

#[cfg(not(windows))]
fn above_normal() {}

/// The workers: the logical processors under the last-level cache (module documentation), asked of the system once.
pub(crate) fn workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(counted)
}

/// `workers` as the system says it now.
fn counted() -> usize {
    let every = std::thread::available_parallelism().map_or(1, |n| n.get());
    match caches() {
        Some(records) => match under_last_level(&records) {
            0 => every,
            n => n,
        },
        None => every,
    }
}

/// The batch's board (module documentation): per point, in the batch's order, what it holds of the machine and what
/// it waits to run. Read by the takers and the points' threads alone; decides no result.
pub(crate) struct Board {
    places: Vec<Place>,
    lock: Mutex<()>,
    /// Told whenever a point may have more room or its turn: a taker ended, a pipeline's thread blocked, a point's
    /// last trajectory taken.
    change: Condvar,
}

#[derive(Default)]
struct Place {
    /// Its trajectories asked for and not yet taken.
    untaken: AtomicUsize,
    /// Its takers under way (`queue`), each holding a thread of the pool.
    live: AtomicUsize,
    /// Its pipeline's own thread is working (not waiting on either pool), holding a core.
    running: AtomicUsize,
}

impl Board {
    /// The board of `points` points, none with anything on it.
    pub fn new(points: usize) -> Board {
        Board { places: (0..points).map(|_| Place::default()).collect(), lock: Mutex::new(()), change: Condvar::new() }
    }
}

/// A point's place on its batch's board.
#[derive(Clone)]
pub(crate) struct Seat {
    board: Arc<Board>,
    point: usize,
}

thread_local! {
    /// The seat of the pipeline this thread runs (its lane), none elsewhere.
    static SEAT: RefCell<Option<Seat>> = const { RefCell::new(None) };
}

impl Seat {
    pub fn new(board: Arc<Board>, point: usize) -> Seat {
        Seat { board, point }
    }

    /// The seat of the pipeline on this thread; where none runs here, a point alone (a board of one).
    pub fn current() -> Seat {
        SEAT.with(|s| s.borrow().clone()).unwrap_or_else(|| Seat::new(Arc::new(Board::new(1)), 0))
    }

    /// `op` run on this thread as its point's pipeline: the seat its own while it runs, its thread counted working.
    pub fn seated<R>(self, op: impl FnOnce() -> R) -> R {
        let before = SEAT.with(|s| s.replace(Some(self.clone())));
        struct Back(Option<Seat>, Seat);
        impl Drop for Back {
            fn drop(&mut self) {
                self.1.working(false);
                let before = self.0.take();
                SEAT.with(|s| *s.borrow_mut() = before);
            }
        }
        self.working(true);
        let _back = Back(before, self);
        op()
    }

    fn place(&self) -> &Place {
        &self.board.places[self.point]
    }

    /// Whether a point before this one has a trajectory not yet taken.
    fn behind(&self) -> bool {
        self.board.places[..self.point].iter().any(|p| p.untaken.load(Ordering::Acquire) > 0)
    }

    /// The takers this point may have under way: none while it is behind; else the pool's threads less those its
    /// forerunners hold (their takers, their pipelines' own threads at work).
    fn room(&self) -> usize {
        if self.behind() {
            return 0;
        }
        let load = |p: &Place| p.live.load(Ordering::Acquire) + p.running.load(Ordering::Acquire);
        workers().saturating_sub(self.board.places[..self.point].iter().map(load).sum())
    }

    /// Waits, outside the pool, until `ready`, looked at again whenever the board changes.
    fn wait_until(&self, mut ready: impl FnMut() -> bool) {
        let mut held = self.board.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !ready() {
            held = self.board.change.wait(held).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Tells the waiting points' threads that the board changed.
    fn tell(&self) {
        drop(self.board.lock.lock().unwrap_or_else(|e| e.into_inner()));
        self.board.change.notify_all();
    }

    /// This point's pipeline thread starts or stops working outside the pool.
    fn working(&self, on: bool) {
        self.place().running.store(on as usize, Ordering::Release);
        if !on {
            self.tell();
        }
    }

    /// `n` of this point's trajectories are no longer waiting to be taken (taken, or let go): where none is left,
    /// the points after it are told.
    fn untake(&self, n: usize) {
        if n > 0 && self.place().untaken.fetch_sub(n, Ordering::AcqRel) == n {
            self.tell();
        }
    }
}

/// `op` as a section of its pipeline's point (module documentation): on the section pool, once no point before it
/// has a trajectory not yet taken; on a thread of either pool, `op` alone (it is in a pool already). Every parallel
/// stretch of the solve but its trajectories goes through here.
pub(crate) fn par<R: Send>(op: impl FnOnce() -> R + Send) -> R {
    let pool = sections();
    if pool.current_thread_index().is_some() || self::pool().current_thread_index().is_some() {
        return op();
    }
    let seat = Seat::current();
    seat.working(false);
    struct Back<'a>(&'a Seat);
    impl Drop for Back<'_> {
        fn drop(&mut self) {
            self.0.working(true);
        }
    }
    let _back = Back(&seat);
    seat.wait_until(|| !seat.behind());
    pool.install(op)
}

/// The jobs `0..count`, each `job(j)` once, taken in j's order by the point's takers on `pool` (module
/// documentation). The caller keeps its takers going from outside the pool, as many as its room allows (`room`, no
/// more than the jobs left), a fresh one as one ends. A run of trajectories; which thread runs a job and when changes
/// nothing of it.
pub(crate) fn queue(count: usize, job: &(dyn Fn(usize) + Sync)) {
    if count == 0 {
        return;
    }
    let seat = Seat::current();
    let next = AtomicUsize::new(0);
    seat.place().untaken.fetch_add(count, Ordering::AcqRel);
    // Whatever is not taken when the run ends (a panic) is let go, so the points after it are not held.
    struct LetGo<'a> {
        seat: &'a Seat,
        next: &'a AtomicUsize,
        count: usize,
    }
    impl Drop for LetGo<'_> {
        fn drop(&mut self) {
            self.seat.untake(self.count.saturating_sub(self.next.load(Ordering::Acquire)));
            self.seat.working(true);
        }
    }
    let _let_go = LetGo { seat: &seat, next: &next, count };
    seat.working(false);
    let takers = Takers { seat: &seat, next: &next, count, job };
    let left = || count.saturating_sub(next.load(Ordering::Acquire));
    let takers = &takers;
    pool().in_place_scope(|s| loop {
        // Takers spawned from here (outside the pool) wait in the pool's queue, not under any thread's work.
        let mut fresh = 0;
        seat.wait_until(|| {
            let live = seat.place().live.load(Ordering::Acquire);
            fresh = seat.room().min(left()).saturating_sub(live);
            left() == 0 || fresh > 0
        });
        if left() == 0 {
            break;
        }
        for _ in 0..fresh {
            seat.place().live.fetch_add(1, Ordering::AcqRel);
            s.spawn(move |_| takers.take());
        }
    });
}

/// A run's takers' common state (`queue`).
struct Takers<'a> {
    seat: &'a Seat,
    next: &'a AtomicUsize,
    count: usize,
    job: &'a (dyn Fn(usize) + Sync),
}

impl Takers<'_> {
    /// The next job, where one is left.
    fn claim(&self) -> Option<usize> {
        let j = self.next.fetch_add(1, Ordering::AcqRel);
        (j < self.count).then(|| {
            self.seat.untake(1);
            j
        })
    }

    /// A taker (module documentation): jobs until none is left, or its point holds more threads than its room (one
    /// ends for each too many).
    fn take(&self) {
        let live = &self.seat.place().live;
        struct Ended<'a>(&'a Seat, &'a AtomicUsize, bool);
        impl Drop for Ended<'_> {
            fn drop(&mut self) {
                if !self.2 {
                    self.1.fetch_sub(1, Ordering::AcqRel);
                }
                self.0.tell();
            }
        }
        let mut ended = Ended(self.seat, live, false);
        loop {
            let room = self.seat.room();
            if live.try_update(Ordering::AcqRel, Ordering::Acquire, |l| (l > room).then(|| l - 1)).is_ok() {
                ended.2 = true;
                return;
            }
            let Some(j) = self.claim() else { return };
            (self.job)(j);
        }
    }
}

/// The relationship of a record of `GetLogicalProcessorInformationEx` that describes a cache.
const RELATION_CACHE: u32 = 2;
/// PROCESSOR_CACHE_TYPE: unified, instruction, data, trace; the instruction and trace caches hold no data.
const CACHE_UNIFIED: u32 = 0;
const CACHE_DATA: u32 = 2;

/// The system's cache records (`SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`, RelationCache), as bytes; none where it
/// cannot say.
#[cfg(windows)]
fn caches() -> Option<Vec<u8>> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    let mut length = 0u32;
    // SAFETY: a null buffer with length 0 asks for the length only.
    unsafe { GetLogicalProcessorInformationEx(RELATION_CACHE, std::ptr::null_mut(), &mut length) };
    if length == 0 {
        return None;
    }
    // u64 words: the records are 8-byte aligned.
    let mut words = vec![0u64; (length as usize).div_ceil(8)];
    // SAFETY: the buffer holds `length` bytes, as the call was told.
    let ok = unsafe { GetLogicalProcessorInformationEx(RELATION_CACHE, words.as_mut_ptr().cast(), &mut length) };
    if ok == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(length as usize).collect();
    Some(bytes)
}

#[cfg(not(windows))]
fn caches() -> Option<Vec<u8>> {
    None
}

/// The logical processors under a data cache of the deepest level in `records` (the cache records' bytes): per record
/// Relationship (u32), Size (u32), then CACHE_RELATIONSHIP -- Level (u8) at 8, Type (u32) at 16, GroupCount (u16) at
/// 38 (0 on systems before it was added: one group), and GROUP_AFFINITY {Mask (u64), Group (u16), 6 reserved} from
/// 40. 0 where no record parses.
fn under_last_level(records: &[u8]) -> usize {
    let u16_at = |b: &[u8], o: usize| b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]));
    let u32_at = |b: &[u8], o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
    let u64_at = |b: &[u8], o: usize| b.get(o..o + 8).map(|s| u64::from_le_bytes(s.try_into().unwrap()));
    // (level, group, mask) of each data cache.
    let mut found: Vec<(u8, u16, u64)> = Vec::new();
    let mut offset = 0;
    while let (Some(relation), Some(size)) = (u32_at(records, offset), u32_at(records, offset + 4)) {
        let record = &records[offset..records.len().min(offset + size as usize)];
        if size == 0 {
            break;
        }
        offset += size as usize;
        let (Some(&level), Some(kind)) = (record.get(8), u32_at(record, 16)) else { continue };
        if relation != RELATION_CACHE || !(kind == CACHE_UNIFIED || kind == CACHE_DATA) {
            continue;
        }
        let groups = u16_at(record, 38).unwrap_or(0).max(1) as usize;
        for g in 0..groups {
            if let (Some(mask), Some(group)) = (u64_at(record, 40 + 16 * g), u16_at(record, 48 + 16 * g)) {
                found.push((level, group, mask));
            }
        }
    }
    let Some(deepest) = found.iter().map(|f| f.0).max() else { return 0 };
    let mut covered: Vec<(u16, u64)> = Vec::new();
    for &(_, group, mask) in found.iter().filter(|f| f.0 == deepest) {
        match covered.iter_mut().find(|c| c.0 == group) {
            Some(c) => c.1 |= mask,
            None => covered.push((group, mask)),
        }
    }
    covered.iter().map(|c| c.1.count_ones() as usize).sum()
}

#[cfg(test)]
mod tests;
