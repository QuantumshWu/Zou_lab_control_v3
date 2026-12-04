//! The step's node (FINAL_8state_pipeline §2.4; spec 13 §8): the middle node of each step is made lean -- the tables'
//! terms per kind (`Tables::lean_j`, read once at the purchase), single-precision tables cut to `LEAN_M` Chebyshev
//! degrees with their bound booked on the node's deviation, the direct terms by one flat program, the decay grouped
//! by target cell. Every other node (the model's build, the purchase, the reported trap) is the full one.
//!
//! `Making::lean` asks for it; `Model::node` marks this thread for the node's duration, as the parts deep in the node
//! (D6, D12, the split) read the mark here.
use std::cell::Cell;

/// The Chebyshev degrees the lean tables keep (the cut's bound booked per term, `LeanSeg::err`).
pub(crate) const LEAN_M: usize = 3;

thread_local! {
    static STEP_NODE: Cell<bool> = const { Cell::new(false) };
    static FULL: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread is making the step's node.
#[inline]
pub(crate) fn step_node() -> bool {
    STEP_NODE.with(|c| c.get())
}

/// Whether this thread's table node is lean: the step's node, unless it is being read again in full (`full`).
#[inline]
pub(crate) fn lean_node() -> bool {
    step_node() && !FULL.with(|c| c.get())
}

/// This thread marked as making the step's node (or not) while held; the mark before restored on drop.
pub(crate) struct StepNode(bool);

impl StepNode {
    pub(crate) fn enter(on: bool) -> StepNode {
        StepNode(STEP_NODE.with(|c| c.replace(on)))
    }
}

impl Drop for StepNode {
    fn drop(&mut self) {
        STEP_NODE.with(|c| c.set(self.0));
    }
}

/// `f` with the step's table node read in full: a lean node whose own tails stay beyond the share with the terms they
/// ask.
pub(crate) fn full<R>(f: impl FnOnce() -> R) -> R {
    let before = FULL.with(|c| c.replace(true));
    let r = f();
    FULL.with(|c| c.set(before));
    r
}
