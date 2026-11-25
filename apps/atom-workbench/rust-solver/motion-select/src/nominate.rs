//! Candidates and their nomination (spec `17_select.md` §1; owner of "提名、代理、结构链", `20_ownership.md` §1).
//!
//! - The explicit set is a union of clusters (`11_atom_scene.md` §2.1). G is the all-ground model, every excited
//!   state folded.
//! - **The proxy**: c_cluster = Γ·tr_cluster(n_e^ref − n_e^G), free, for the order alone, its sign not read; an
//!   instantaneous term only -- A is dominated by the state term, the units' contributions do not add.
//! - **The order**: clusters by |proxy| descending, read on the paths; the nominations its prefixes, cumulative
//!   candidates: G, G + the first cluster, G + the first two, …
//! - **The structural chain**: where G runs away at every scout start (scattering beyond any state of the atom,
//!   `14_step.md` §8) the paths do not get past their starts; the scout runs on the chain's next model, and so on up,
//!   the top one folding nothing. The choice is then made on that scout among the chain's models above it.
//!   (`02_pipeline.md` step 4 assigns the chain to `motion-model::structure`; `17_select.md` §1 publishes it here.)

use crate::select::Scouted;
use motion_atom::Atom;
use motion_model::Retained;

/// A candidate model (spec §1).
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub p: Retained,
    /// The clusters it holds explicit (indices into `Atom::clusters`).
    pub clusters: Vec<usize>,
    /// Its last cluster's |proxy| (1/µs), the order's key.
    pub proxy: f64,
}

/// The structural chain: G first, then each next model up, the last folding nothing (spec §1).
#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    pub models: Vec<Retained>,
}

impl Chain {
    /// The structural chain of the atom (spec §1). Guarantee: G first, every model's P a superset of the one before,
    /// the last all 32 states. Work: none counted.
    pub fn of(atom: &Atom) -> Chain {
        todo!()
    }
}

/// The nominations in order, the cumulative prefixes by |proxy| descending (spec §1). Owner: "提名、代理". Precondition:
/// `scouted` the scout's paths on its model. Guarantee: G first. Work: the proxies' traces on the paths' nodes, counted.
pub fn nominate(scouted: &Scouted, atom: &Atom) -> Vec<Candidate> {
    todo!()
}
