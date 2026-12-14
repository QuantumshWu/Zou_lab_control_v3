//! The step's parts, timed for a measurement between `begin` and `take`.
//! The ordinary solver has no consumer of this table. Both use the same code.
//!
//! - **One table.** `Part` lists every row of a step, of the trajectory loop and of the node, with its name
//!   (`Part::name`), its row its place in `Part::ALL`; the table node's stages follow, the lean node's and then the
//!   lifted node's, k the stage number `tables/read.rs` gives them (`STAGE_NAMES`). No other numbering is written.
//! - **A mark** (`mark`) adds the time-stamp counter's ticks since the caller's last mark to its row and one call.
//!   Marks count only inside a trajectory's run (`trajectory_begin` .. `trajectory_end`); everywhere else (the
//!   model-error reading's own nodes, the tables' purchase) they cost the flag's read alone.
//! - **Classes.** At a step's end its rows go into its class: a reading step (one that crosses an output and makes the
//!   lifted node for it) or not, times the efficiency class of the logical processor the step ended on (the system's
//!   `EfficiencyClass`; on a hybrid processor the performance cores are the higher class). The rows of a trajectory
//!   outside its steps (its begin, its windows' close, its whole) go into "outside", counted per trajectory.
//! - **Collection.** Each trajectory's end merges the thread's classes into the process's table; `take` hands it over
//!   and empties it. Nothing is written to a result, a record or a log: the measurement entry (`motion-solve`
//!   `measure.rs`, `measure::measure` and `measure::fates`) takes the table and prints it (`report`).
//! - **Cost** (measured, TIME_app_pgc3d.md §8): a step that reads nothing makes about 28 marks, 14 node-stage marks
//!   and one count, a reading step about 30, 29 and one; a mark is one `rdtsc` and a thread-local add, 40–55 cycles
//!   alone (`tests::a_mark_s_cost`), a step's end one `GetCurrentProcessorNumber` and its rows' add. On the app's
//!   startup example, pinned to one performance core, the probes add about 2600 cycles to a step of about 210 000
//!   (1.3 %); no probe sits in a loop inside a step. A row of fewer than about 100 ticks a step is mostly the mark's
//!   own cost.
//!
//! Readers: the measurement entry's `[parts]` lines; the per-step tables of `RELEASE_8state_status.md` and
//! `TIME_app_pgc3d.md` are made from them.

use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};

/// The table node's stages, in `tables/read.rs`'s own stage numbers (its `stage(k, ..)` calls, and its tests'
/// `STAGES` profile): the name of stage k is `STAGE_NAMES[k]`.
pub const STAGE_NAMES: [&str; STAGES] = [
    "D2 norms",
    "D4 tail preparation",
    "D5 Chebyshev",
    "D6 direct terms",
    "D7 sums by level",
    "D8 terms chosen",
    "D9 lean lay / coordinates beyond J*",
    "D11 kinds and tails",
    "D11 lift lay and deviation",
    "D12 split and decay",
    "D10 lay",
    "D11 one more term (a turn)",
    "D3 atoms",
    "D3 coordinates",
    "D3 group weights",
];
/// The table node's stages (`STAGE_NAMES`).
pub const STAGES: usize = 15;

/// The parts (module documentation): one row each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Part {
    // The step (motion-step `step.rs`, `Step::attempt_kernel`).
    ReferenceFlow,
    Node,
    SetUp,
    Decomposition,
    ClosedPrepare,
    ClosedStart,
    JumpSearch,
    Kick,
    StatesAt,
    CoupledKernel,
    Readings,
    Jump,
    Remainder,
    DiffusionPass,
    Factor,
    Brownian,
    StepEnd,
    // The node (motion-model `model.rs`, `Model::node`).
    Beams,
    TableNode,
    PointFold,
    // The trajectory loop (motion-step `trajectory.rs`).
    Attempt,
    AdvanceRest,
    WindowsAdd,
    WindowsEnds,
    WindowsStretch,
    WindowsShift,
    RunRead,
    LossEnergy,
    GridRest,
    Advance,
    Begin,
    WindowsClose,
    Trajectory,
    // Counts (no time).
    ClosedBranch,
    CoupledBranch,
    LeanFellBack,
}

impl Part {
    /// Every part, in its rows' order (a part's row is its place here: `Part::row`).
    pub const ALL: [Part; 36] = [
    Part::ReferenceFlow,
    Part::Node,
    Part::SetUp,
    Part::Decomposition,
    Part::ClosedPrepare,
    Part::ClosedStart,
    Part::JumpSearch,
    Part::Kick,
    Part::StatesAt,
    Part::CoupledKernel,
    Part::Readings,
    Part::Jump,
    Part::Remainder,
    Part::DiffusionPass,
    Part::Factor,
    Part::Brownian,
    Part::StepEnd,
    Part::Beams,
    Part::TableNode,
    Part::PointFold,
    Part::Attempt,
    Part::AdvanceRest,
    Part::WindowsAdd,
    Part::WindowsEnds,
    Part::WindowsStretch,
    Part::WindowsShift,
    Part::RunRead,
    Part::LossEnergy,
    Part::GridRest,
    Part::Advance,
    Part::Begin,
    Part::WindowsClose,
    Part::Trajectory,
    Part::ClosedBranch,
    Part::CoupledBranch,
    Part::LeanFellBack,
    ];

    /// The part's name (the report's words).
    pub fn name(self) -> &'static str {
        match self {
            Part::ReferenceFlow => "step: reference half flow",
            Part::Node => "step: node (lean, the lift beside it on a reading step; whole model.node)",
            Part::SetUp => "step: set-up (slots, prediction, frame, hazard)",
            Part::Decomposition => "kernel: decomposition",
            Part::ClosedPrepare => "kernel: closed form prepared",
            Part::ClosedStart => "kernel: closed form started",
            Part::JumpSearch => "kernel: jump search",
            Part::Kick => "kernel: kick",
            Part::StatesAt => "kernel: states at the stops, middle and end",
            Part::CoupledKernel => "kernel: coupled walk (run)",
            Part::Readings => "output: readings' rows",
            Part::Jump => "jump: channels, emission, loss",
            Part::Remainder => "kernel: the walk again after a jump (restart)",
            Part::DiffusionPass => "diffusion: the one pass on the jump elements (rate, drift, scale)",
            Part::Factor => "diffusion: factor",
            Part::Brownian => "brownian increment",
            Part::StepEnd => "step: end (spreading, flow, state)",
            Part::Beams => "node: per beam (FoldPoint::of)",
            Part::TableNode => "node: table lookup (table_node)",
            Part::PointFold => "node: point fold where the table refused",
            Part::Attempt => "loop: the step's attempt (whole)",
            Part::AdvanceRest => "loop: advance's rest (copies)",
            Part::WindowsAdd => "windows: stretch added",
            Part::WindowsEnds => "windows: ends read inside the stretch",
            Part::WindowsStretch => "windows: the stretch's integrals",
            Part::WindowsShift => "windows: the sums and origins moved on",
            Part::RunRead => "output: Run::read",
            Part::LossEnergy => "loop: loss energy",
            Part::GridRest => "loop: grid step's rest",
            Part::Advance => "loop: advance (whole)",
            Part::Begin => "loop: trajectory begun",
            Part::WindowsClose => "windows: closed and matched",
            Part::Trajectory => "loop: trajectory (whole)",
            Part::ClosedBranch => "count: closed branch",
            Part::CoupledBranch => "count: coupled branch",
            Part::LeanFellBack => "count: lean node read again in full",
        }
    }

    /// The part's row: its place in `Part::ALL` (the declaration's order; `parts::tests` holds them equal).
    #[inline(always)]
    fn row(self) -> usize {
        self as usize
    }
}

/// The rows: the parts, then the lean node's stages, then the lifted node's.
pub const ROWS: usize = Part::ALL.len() + 2 * STAGES;

/// A table node stage's row.
#[inline(always)]
fn stage_row(lift: bool, k: usize) -> usize {
    Part::ALL.len() + if lift { STAGES } else { 0 } + k.min(STAGES - 1)
}

/// A row's name: the part's, or the stage's behind its node.
fn row_name(row: usize) -> String {
    let parts = Part::ALL.len();
    if row < parts {
        Part::ALL[row].name().to_string()
    } else if row < parts + STAGES {
        format!("lean node {}", STAGE_NAMES[row - parts])
    } else {
        format!("lifted node {}", STAGE_NAMES[row - parts - STAGES])
    }
}

/// The efficiency classes the step classes are kept for (the system reports a byte; four cover every processor
/// shipped).
const KINDS: usize = 4;
/// The step classes (reading or not × efficiency class) and "outside".
const CLASSES: usize = 2 * KINDS + 1;
const OUTSIDE: usize = 2 * KINDS;

/// One class's rows: ticks and calls per row, and its steps (trajectories for "outside").
#[derive(Clone, Copy)]
pub struct Rows {
    pub ticks: [u64; ROWS],
    pub calls: [u64; ROWS],
    pub steps: u64,
}

impl Rows {
    const EMPTY: Rows = Rows { ticks: [0; ROWS], calls: [0; ROWS], steps: 0 };

    fn add(&mut self, o: &Rows) {
        for i in 0..ROWS {
            self.ticks[i] += o.ticks[i];
            self.calls[i] += o.calls[i];
        }
        self.steps += o.steps;
    }
}

/// A thread's rows: the step under way's, and its classes' since the last merge.
struct Local {
    on: bool,
    reading: bool,
    current: Rows,
    classes: [Rows; CLASSES],
    /// The node under way: its last stage mark and whether it is the lifted node.
    node: (u64, bool),
}

thread_local! {
    static LOCAL: RefCell<Local> = const {
        RefCell::new(Local { on: false, reading: false, current: Rows::EMPTY, classes: [Rows::EMPTY; CLASSES], node: (0, false) })
    };
}

/// The process's table: the classes merged and the trajectories merged.
static TABLE: Mutex<Option<(Box<[Rows; CLASSES]>, u64)>> = Mutex::new(None);

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Start measuring a set of runs. The measurement harness calls this
/// before dispatching trajectories and takes the table after they join.
/// The flag only gates timing. The table is protected by its own lock.
pub fn begin() {
    ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[inline(always)]
fn enabled() -> bool {
    ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// A zero mark skips the entire chain of timestamps when nobody is measuring.
#[inline(always)]
pub fn now() -> u64 {
    if enabled() { clock() } else { 0 }
}

#[inline(always)]
fn clock() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: rdtsc reads the time-stamp counter; no memory is touched.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        static BEGUN: OnceLock<std::time::Instant> = OnceLock::new();
        (BEGUN.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64).saturating_add(1)
    }
}

/// The ticks since `since` to `part`, one call; returns now (the caller's next mark starts there).
#[inline(always)]
pub fn mark(part: Part, since: u64) -> u64 {
    if since == 0 { return 0; }
    let t = clock();
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.on {
            let r = part.row();
            l.current.ticks[r] += t.wrapping_sub(since);
            l.current.calls[r] += 1;
        }
    });
    t
}

/// One call to `part`, no time (the counts).
#[inline(always)]
pub fn count(part: Part) {
    if !enabled() { return; }
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.on {
            l.current.calls[part.row()] += 1;
        }
    });
}

/// A table node starts (`tables/read.rs` `node_into`): its stages are the lifted node's where `lift`.
#[inline(always)]
pub fn node_begin(lift: bool) {
    if !enabled() { return; }
    let t = clock();
    LOCAL.with(|l| l.borrow_mut().node = (t, lift));
}

/// The table node's stage k (`STAGE_NAMES`) ends now.
#[inline(always)]
pub fn node_stage(k: usize) {
    if !enabled() { return; }
    let t = clock();
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        let (since, lift) = l.node;
        if l.on {
            let r = stage_row(lift, k);
            l.current.ticks[r] += t.wrapping_sub(since);
            l.current.calls[r] += 1;
        }
        l.node = (t, lift);
    });
}

/// A trajectory's run begins on this thread: the marks count from here.
pub fn trajectory_begin() {
    if !enabled() { return; }
    LOCAL.with(|l| l.borrow_mut().on = true);
}

/// A step begins; `reading` whether it reads an output.
#[inline(always)]
pub fn step_begin(reading: bool) {
    if !enabled() { return; }
    LOCAL.with(|l| l.borrow_mut().reading = reading);
}

/// The step ends: its rows into its class.
#[inline(always)]
pub fn step_end() {
    if !enabled() { return; }
    let kind = efficiency_class(processor()).min(KINDS - 1);
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if !l.on {
            return;
        }
        let class = if l.reading { KINDS + kind } else { kind };
        let current = l.current;
        l.classes[class].add(&current);
        l.classes[class].steps += 1;
        l.current = Rows::EMPTY;
    });
}

/// The trajectory's run ends: its rows outside the steps into "outside", the thread's classes into the process's
/// table, the marks off.
pub fn trajectory_end() {
    if !enabled() { return; }
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        let current = l.current;
        l.classes[OUTSIDE].add(&current);
        l.classes[OUTSIDE].steps += 1;
        l.current = Rows::EMPTY;
        l.on = false;
        let mut table = TABLE.lock().expect("the parts' table");
        let (merged, trajectories) = table.get_or_insert_with(|| (Box::new([Rows::EMPTY; CLASSES]), 0));
        for c in 0..CLASSES {
            merged[c].add(&l.classes[c]);
            l.classes[c] = Rows::EMPTY;
        }
        *trajectories += 1;
    });
}

/// Stop measuring and empty the table after all trajectories have joined.
pub fn take() -> Taken {
    ENABLED.store(false, std::sync::atomic::Ordering::Relaxed);
    let (classes, trajectories) = TABLE.lock().expect("the parts' table").take().unwrap_or_else(|| (Box::new([Rows::EMPTY; CLASSES]), 0));
    Taken { classes, trajectories }
}

/// A taken table (`take`).
pub struct Taken {
    pub classes: Box<[Rows; CLASSES]>,
    pub trajectories: u64,
}

impl Taken {
    /// The report, one `[parts]` line a row (module documentation): per class with steps its name and steps, then per
    /// row with calls `label  class  part  calls  calls/step  µs/step  ticks/step`, a step class's rows per step of the
    /// class, "outside" per trajectory. `ticks_per_us` the time-stamp counter's rate (`ticks_per_us`); the core cycles
    /// are µs × the core's clock (`core_ghz`).
    pub fn report(&self, label: &str, ticks_per_us: f64) -> String {
        let classes = classes_by_kind();
        let mut s = format!("[parts] {label}: {} trajectories; time-stamp counter {ticks_per_us:.1} ticks/µs; efficiency classes {classes}\n", self.trajectories);
        for c in 0..CLASSES {
            let rows = &self.classes[c];
            if rows.steps == 0 {
                continue;
            }
            let class = match c {
                OUTSIDE => "outside".to_string(),
                c if c < KINDS => format!("nonreading class {c}"),
                c => format!("reading class {}", c - KINDS),
            };
            let per = if c == OUTSIDE { "trajectory" } else { "step" };
            s += &format!("[parts] {label}\t{class}\t{} {per}s\n", rows.steps);
            s += &format!("[parts] {label}\t{class}\tpart\tcalls\tcalls/{per}\tµs/{per}\tticks/{per}\n");
            let n = rows.steps as f64;
            for r in 0..ROWS {
                if rows.calls[r] == 0 {
                    continue;
                }
                let name = row_name(r);
                let ticks = rows.ticks[r] as f64;
                s += &format!("[parts] {label}\t{class}\t{name}\t{}\t{:.4}\t{:.4}\t{:.0}\n", rows.calls[r], rows.calls[r] as f64 / n, ticks / ticks_per_us / n, ticks / n);
            }
        }
        s
    }
}

/// The time-stamp counter's ticks per µs, against `Instant` over a 50 ms spin (the measurement entry's, once).
pub fn ticks_per_us() -> f64 {
    static RATE: OnceLock<f64> = OnceLock::new();
    *RATE.get_or_init(|| {
        let (i0, t0) = (std::time::Instant::now(), clock());
        while i0.elapsed().as_secs_f64() < 0.05 {}
        let (i1, t1) = (std::time::Instant::now(), clock());
        t1.wrapping_sub(t0) as f64 / ((i1 - i0).as_secs_f64() * 1e6)
    })
}

/// The calling thread's core clock now (GHz): a dependent chain of 3·10⁷ 64-bit multiplies, 3 clocks each, timed by
/// the time-stamp counter (LIMIT_F §53.1: an add chain is folded at renaming and reads 3 times too fast).
#[cfg(target_arch = "x86_64")]
pub fn core_ghz() -> f64 {
    let turns = 1_000_000u64;
    let c = std::hint::black_box(0x9E37_79B9_7F4A_7C15u64);
    let mut x = std::hint::black_box(12345u64);
    let t0 = clock();
    for _ in 0..turns {
        // SAFETY: register-only multiplies.
        unsafe {
            core::arch::asm!(
                "imul {x}, {c}", "imul {x}, {c}", "imul {x}, {c}", "imul {x}, {c}", "imul {x}, {c}",
                "imul {x}, {c}", "imul {x}, {c}", "imul {x}, {c}", "imul {x}, {c}", "imul {x}, {c}",
                x = inout(reg) x, c = in(reg) c, options(nomem, nostack, pure)
            );
        }
    }
    let t1 = clock();
    std::hint::black_box(x);
    30.0 * turns as f64 / (t1.wrapping_sub(t0) as f64 / ticks_per_us() * 1e3)
}
#[cfg(not(target_arch = "x86_64"))]
pub fn core_ghz() -> f64 {
    f64::NAN
}

/// The logical processor this thread runs on now (within its group).
#[cfg(windows)]
fn processor() -> usize {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcessorNumber() -> u32;
    }
    // SAFETY: no arguments.
    unsafe { GetCurrentProcessorNumber() as usize }
}
#[cfg(not(windows))]
fn processor() -> usize {
    0
}

/// A logical processor's efficiency class (0 where the system does not say).
fn efficiency_class(processor: usize) -> usize {
    efficiency_classes().get(processor).copied().unwrap_or(0) as usize
}

/// "class: processors" for the report's head.
fn classes_by_kind() -> String {
    let all = efficiency_classes();
    let top = all.iter().copied().max().unwrap_or(0);
    (0..=top).map(|k| format!("{k}: {:?}", all.iter().enumerate().filter(|(_, &c)| c == k).map(|(p, _)| p).collect::<Vec<_>>())).collect::<Vec<_>>().join("; ")
}

/// Per logical processor of group 0 its efficiency class: `GetLogicalProcessorInformationEx` RelationProcessorCore
/// records -- Relationship (u32), Size (u32), then PROCESSOR_RELATIONSHIP: Flags (u8) at 8, EfficiencyClass (u8) at 9,
/// GroupCount (u16) at 30, GROUP_AFFINITY {Mask (u64), Group (u16), 6 reserved} from 32. Empty where it cannot say.
fn efficiency_classes() -> &'static [u8] {
    static CLASSES: OnceLock<Vec<u8>> = OnceLock::new();
    CLASSES.get_or_init(|| {
        let Some(records) = processor_cores() else { return Vec::new() };
        let u16_at = |o: usize| records.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]));
        let u32_at = |o: usize| records.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        let u64_at = |o: usize| records.get(o..o + 8).map(|s| u64::from_le_bytes(s.try_into().expect("8 bytes")));
        let mut out = vec![0u8; 64];
        let mut offset = 0;
        while let (Some(_), Some(size)) = (u32_at(offset), u32_at(offset + 4)) {
            if size == 0 {
                break;
            }
            let class = records.get(offset + 9).copied().unwrap_or(0);
            let groups = u16_at(offset + 30).unwrap_or(0).max(1) as usize;
            for g in 0..groups {
                if let (Some(mask), Some(0)) = (u64_at(offset + 32 + 16 * g), u16_at(offset + 40 + 16 * g)) {
                    for (p, c) in out.iter_mut().enumerate() {
                        if mask >> p & 1 == 1 {
                            *c = class;
                        }
                    }
                }
            }
            offset += size as usize;
        }
        out
    })
}

/// The system's processor-core records (bytes); none where it cannot say.
#[cfg(windows)]
fn processor_cores() -> Option<Vec<u8>> {
    /// RelationProcessorCore.
    const RELATION_PROCESSOR_CORE: u32 = 0;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    let mut length = 0u32;
    // SAFETY: a null buffer with length 0 asks for the length only.
    unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut length) };
    if length == 0 {
        return None;
    }
    // u64 words: the records are 8-byte aligned.
    let mut words = vec![0u64; (length as usize).div_ceil(8)];
    // SAFETY: the buffer holds `length` bytes, as the call was told.
    let ok = unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, words.as_mut_ptr().cast(), &mut length) };
    (ok != 0).then(|| words.iter().flat_map(|w| w.to_le_bytes()).take(length as usize).collect())
}
#[cfg(not(windows))]
fn processor_cores() -> Option<Vec<u8>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One table: a part's row is its place in `Part::ALL`, every part listed once, every row named.
    #[test]
    fn a_part_s_row_is_its_place_in_the_table() {
        for (i, p) in Part::ALL.iter().enumerate() {
            assert_eq!(p.row(), i, "{p:?}");
        }
        for r in 0..ROWS {
            assert!(!row_name(r).is_empty(), "row {r}");
        }
        assert_eq!(stage_row(true, STAGES - 1), ROWS - 1);
    }

    /// Marks count inside a trajectory's run alone, into the step's class; the rest of the run into "outside".
    #[test]
    fn marks_count_inside_a_run_alone() {
        assert_eq!(now(), 0);
        trajectory_begin();
        step_begin(true);
        assert_eq!(mark(Part::Brownian, now()), 0);
        node_begin(false);
        node_stage(3);
        step_end();
        trajectory_end();
        assert_eq!(take().trajectories, 0);

        begin();
        mark(Part::Brownian, now());
        trajectory_begin();
        step_begin(true);
        let t = mark(Part::Brownian, now());
        node_begin(false);
        node_stage(3);
        mark(Part::Node, t);
        step_end();
        mark(Part::WindowsClose, now());
        trajectory_end();
        mark(Part::Brownian, now());
        let taken = take();
        assert_eq!(now(), 0);
        assert_eq!(taken.trajectories, 1);
        let reading: u64 = (KINDS..2 * KINDS).map(|c| taken.classes[c].steps).sum();
        let calls = |c: usize, r: usize| taken.classes[c].calls[r];
        let class = (KINDS..2 * KINDS).find(|&c| taken.classes[c].steps == 1).expect("the reading step's class");
        assert_eq!(reading, 1);
        assert_eq!(calls(class, Part::Brownian.row()), 1);
        assert_eq!(calls(class, Part::Node.row()), 1);
        assert_eq!(calls(class, stage_row(false, 3)), 1);
        assert_eq!(calls(OUTSIDE, Part::WindowsClose.row()), 1);
        assert_eq!(taken.classes[OUTSIDE].steps, 1);
        assert!(taken.report("test", ticks_per_us()).contains("lean node D6 direct terms"));
    }

    /// The probes' own cost, alone in a loop (TIME_app_pgc3d.md §8): ticks per mark, per stage mark and per step's
    /// end, inside a run. Run by hand, pinned to one core:
    /// `motion_cargo.ps1 test -p motion-core --lib -- parts::tests::a_mark_s_cost --ignored --nocapture`.
    #[test]
    #[ignore]
    fn a_mark_s_cost() {
        const TURNS: u64 = 10_000_000;
        begin();
        trajectory_begin();
        let t0 = now();
        let mut t = t0;
        for _ in 0..TURNS {
            t = mark(std::hint::black_box(Part::Brownian), t);
        }
        let marks = now().wrapping_sub(t0) as f64 / TURNS as f64;
        node_begin(false);
        let t0 = now();
        for _ in 0..TURNS {
            node_stage(std::hint::black_box(3));
        }
        let stages = now().wrapping_sub(t0) as f64 / TURNS as f64;
        let ends = TURNS / 100;
        let t0 = now();
        for _ in 0..ends {
            step_begin(std::hint::black_box(false));
            step_end();
        }
        let steps = now().wrapping_sub(t0) as f64 / ends as f64;
        trajectory_end();
        let _ = take();
        let ghz = core_ghz();
        let rate = ticks_per_us();
        let cycles = |ticks: f64| ticks / rate * 1e3 * ghz;
        println!(
            "[parts] cost: core {ghz:.3} GHz, counter {rate:.1} ticks/µs; a mark {marks:.1} ticks = {:.1} cycles; a node stage {stages:.1} ticks = {:.1} cycles; a step's begin and end {steps:.1} ticks = {:.1} cycles",
            cycles(marks),
            cycles(stages),
            cycles(steps)
        );
    }
}
