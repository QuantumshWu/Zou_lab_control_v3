//! The model's side of the tables, ready for the switch-over (spec `13_node.md` §2.4, §7, §8, §9): `Model::buy` calls
//! `buy_tables`, `Model::node` calls `table_node` and falls back to the point fold where it is refused.

use super::fit::Residuals;
use super::purchase::{buy, Purchase};
use super::read::{node_into, NodeInputs, Refused, TableScratch, Tables, TermsRule};
use super::{Kinematics, Walked};
use crate::fold::{FoldPlan, FoldPoint as Point};
use crate::node::flat::{take_node, with_buffers, Making, ModelId, NodeLayout, NodeRef};
use motion_core::{Vec3, Work};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// What the model hands the purchase (crate-internal): its plan and layout, the kinematics, the beams' directions, the
/// point maker (the fold's `Point::of`), the account's factor; the truncation and the members' spread (`inputs_at`)
/// are the plan's. The frame's −f(θ_s) is the plan's own.
pub(crate) struct ModelSide<'a> {
    pub fold: &'a FoldPlan,
    pub layout: &'a Arc<NodeLayout>,
    pub kinematics: &'a Kinematics,
    pub directions: &'a [Vec3],
    pub point: &'a dyn Fn(Vec3, Vec3) -> Point,
    pub factor: &'a dyn Fn([f64; 2]) -> f64,
    /// The model's spectral tables (the purchase's samples by clusters).
    pub spectra: Option<&'a crate::fold::SpectralTables>,
    /// X's bound over the reach, once per model (`FoldPlan::member_spread_bound`): every table node's x_W reads it.
    pub member_spread: f64,
    /// The split, where the model splits (D12 then `split_into_flat` in place of the decay).
    pub split: Option<&'a crate::split::Split>,
}

/// A node's extra inputs at a point (spec 12 §5.2, §5.10): the tweezer's truncation, absolute [Δ_T, Δ_Λ], by
/// `truncation_of` on the sizes and coefficients the plan's atoms hold (as the point fold reads it), and the members'
/// spread X: the model's bound over the reach (`FoldPlan::member_spread_bound`, once per model; AUDIT2 E18).
pub(crate) fn inputs_at(side: &ModelSide, point: &Point) -> ([f64; 2], f64) {
    let atoms = &side.fold.atoms;
    let (_, truncation) = crate::fold::truncation_of(&atoms.power_sizes, &atoms.power_coefficients, atoms.radius, atoms.recoil, atoms.terms, point.tweezer_delta);
    (truncation, side.member_spread)
}

/// `Model::buy` (spec §2.4): the residuals, then C1–C12 on the scout's walk. `Ok(None)` is no tables (the model's nodes
/// all the point fold): a plan without a tabled element, a scout without nodes, or a purchase within no target; Err
/// where the fold fails. Work: all of it.
pub(crate) fn buy_tables(side: &ModelSide, walked: &Walked) -> Result<(Option<Arc<Tables>>, Work), String> {
    // A plan with no tabled element (every term direct, e.g. a tweezer alone): the tables would hold nothing, and a node
    // read off them is the point fold's direct terms with the tables' reading on top -- none bought.
    if side.fold.tables.is_empty() {
        return Ok((None, Work(0.0)));
    }
    let (residuals, mut work) = Residuals::of(side.fold, side.kinematics);
    if walked.nodes == 0 {
        return Ok((None, work));
    }
    let pur = Purchase {
        fold: side.fold,
        residuals: &residuals,
        layout: side.layout,
        points: walked.points(),
        low: walked.least_s,
        kappa_escape: side.kinematics.kappa_escape,
        directions: side.directions.to_vec(),
        point: side.point,
        inputs: &|p: &Point| inputs_at(side, p),
        factor: side.factor,
        spectra: side.spectra,
    };
    let (out, w) = buy(&pur)?;
    work += w;
    Ok((out.ok().map(Arc::new), work))
}

/// A piece [a, b]'s worst bounds at `orders` terms, and its two halves' (tests: the bounds against the halving).
#[cfg(test)]
pub(crate) fn halved_bounds(side: &ModelSide, walked: &Walked, a: f64, b: f64, orders: usize) -> Result<[[f64; 2]; 3], String> {
    let (residuals, _) = Residuals::of(side.fold, side.kinematics);
    let pur = Purchase {
        fold: side.fold,
        residuals: &residuals,
        layout: side.layout,
        points: walked.points(),
        low: walked.least_s,
        kappa_escape: side.kinematics.kappa_escape,
        directions: side.directions.to_vec(),
        point: side.point,
        inputs: &|p: &Point| inputs_at(side, p),
        factor: side.factor,
        spectra: side.spectra,
    };
    super::purchase::halved(&pur, a, b, orders)
}

/// `Model::node` off the tables (spec §8, §9): a node from the model's pool, D2–D12 at the run's share; refused
/// (counted) where the tables do not read the point -- the caller then takes the next tables or the point fold. The
/// scratch lives in the thread's buffers of `model`, one for each of its tables (`place`, the model's order): a node
/// read off another table leaves this one's caches as they are.
pub(crate) fn table_node(model: &Arc<ModelId>, side: &ModelSide, tables: &Tables, place: usize, point: &Point, making: Making) -> Result<NodeRef, Refused> {
    let mut node = take_node(model, side.layout);
    let started = node.start(point.r, point.kappa, point.t, making);
    let (truncation, member_spread) = inputs_at(side, point);
    let inputs = NodeInputs { truncation, member_spread };
    let rule = TermsRule::Share(tables.share);
    let made = with_buffers(model.id, |b| {
        let sc = table_scratch(b, place);
        node_into(side.fold, tables, point, making, rule, &inputs, side.split, sc, &mut node)
    });
    match made {
        Ok(m) => {
            if m.beyond {
                tables.beyond.fetch_add(1, Ordering::Relaxed);
            }
            node.work += started;
            Ok(node)
        }
        Err(e) => {
            tables.refused.fetch_add(1, Ordering::Relaxed);
            Err(e)
        }
    }
}

/// The thread's scratch of the model's tables at `place` (the model's order), made where it is not yet.
pub(crate) fn table_scratch(b: &mut crate::node::flat::NodeBuffers, place: usize) -> &mut TableScratch {
    let all = b.table.get_or_insert_with(|| Box::new(Vec::<TableScratch>::new()));
    let all = all.downcast_mut::<Vec<TableScratch>>().expect("the tables' scratch");
    if all.len() <= place {
        all.resize_with(place + 1, TableScratch::default);
    }
    &mut all[place]
}

/// The tables' run record (spec 20 §3): the cover's least s, the shares, the pair, the refusals and the nodes beyond.
pub(crate) fn record(tables: &Tables) -> super::TableRecord {
    super::TableRecord {
        low: tables.low,
        shares: (tables.share[0], tables.share[1]),
        terms: (tables.pair[0], tables.pair[1]),
        refused: tables.refused.load(Ordering::Relaxed),
        beyond: tables.beyond.load(Ordering::Relaxed),
    }
}
