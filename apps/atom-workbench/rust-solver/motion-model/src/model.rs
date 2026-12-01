//! The run model of one P (spec `13_node.md` §7; `02_pipeline.md` step 5): the structure, the fold, the split and
//! the tables, built once and read-only. Skeleton-added file: the spec names `Model` and its methods in §7 without a
//! file of its own.
//!
//! The build, in order: the frame on the tweezer reference's static energies (`Floquet::choose`); the structure
//! (`Structure::of`); the fold (`Rs::of`); the reach (`Reach::of`); with the selection's errors, the drop tier
//! (`DropBound::sup_norms`, `choose`) and the fold again on the dropped structure; the split's certificate and, where
//! it splits, its second-order prior at the structure point (trap centre, atom at rest) with the selection's τ_mem
//! there (`12_structure_fold.md` §6.4); the tables (`Plan::buy`). Every node the model gives, table or point fold, is
//! split in place where the model splits (`split_into`).

use crate::fold::{point_into, SpectralTables, Atoms, Blocks, FoldPlan, FoldPoint, FoldScratch, Rs, Tweezer};
use crate::node::flat::{take_node, with_buffers, Making, ModelId, NodeLayout, NodeRef};
use crate::structure::{factor, layout_of_plan, sup_norms_plan, Account, LayoutSplit};
use crate::node::{Class, Node};
use crate::split::{certify, lay_split, second_order_flat, Split};
use crate::structure::{DropBound, DropCandidate, Retained, Structure};
use crate::tables::{buy_tables, table_node, Kinematics, ModelSide, Plan, Reach, Walked};
use motion_atom::{Atom, Cluster, Depths, Floquet, Quadratic, Scene, GROUND};
use motion_core::units::{ORDER, POPULATION_TARGET, TEMPERATURE_TARGET, UNIT_ROUNDOFF};
use motion_core::{Vec3, Work, COMPLEX};
use std::sync::Arc;

/// One P's run model (spec §7).
#[derive(Clone, Debug)]
pub struct Model {
    scene: Arc<Scene>,
    atom: Arc<Atom>,
    tweezer: Arc<Tweezer>,
    p: Retained,
    /// The structure (B9, B11, B13) of the new path: its beats the layout's slots (the nodes').
    structure: Structure,
    rs: Rs,
    split: Split,
    /// The tables, or none where they cannot be bought within the targets (every node then the point fold).
    plan: Option<Arc<Plan>>,
    /// The reach's kinematic part (the purchase's κ_esc and the beams' directions).
    kinematics: Kinematics,
    /// X's bound over the reach (`FoldPlan::member_spread_bound`), the table nodes' x_W input, once per model.
    member_spread: f64,
    /// The model-error account and the run's length T (µs) the tables' W factor reads with the drop's Y.
    account: Account,
    duration: f64,
    /// The photon classes (the layout's).
    classes: Vec<Class>,
    /// The beams' unit directions (the purchase's C1, C5).
    directions: Vec<Vec3>,
    reach: Reach,
    clusters: Vec<Cluster>,
    frame: Floquet,
    /// P's states' frame vectors θ_s, in P's order.
    state_frames: Vec<Vec<i64>>,
    /// P's states' frame wave vectors K_s = Σ_g θ_s,g·k_g (rad/µm), in P's order.
    state_waves: Vec<Vec3>,
    /// The fold's plan after the drop (B8, B11, B12) and the node layout (B10): the new node's path.
    fold: Arc<FoldPlan>,
    layout: Arc<NodeLayout>,
    /// The folded blocks' spectra tabled in s (`12_structure_fold.md` §7.5), made once with the model; every point
    /// fold of the model reads it.
    spectra: Arc<SpectralTables>,
    /// The model's number for the per-thread buffers and its node pool; the last clone's drop forgets this thread's
    /// buffers.
    id: Arc<ModelId>,
}

/// The new path's model pieces (B5–B13): the plan, the structure, the layout and what the split needs of them.
struct FoldPath {
    plan: Arc<FoldPlan>,
    layout: Arc<NodeLayout>,
    structure: Structure,
    /// The largest photon wave number (the classes' absorbed bound).
    absorbed: f64,
}

/// A plan with the beats `gone` dropped and its slots settled (B11's first step on a draft; spec §3.2, §8): the
/// masked terms for the structure's tiers.
fn settled(plan: &FoldPlan, gone: &[Vec<i32>]) -> (FoldPlan, Vec<(u32, u32, Vec<i32>)>) {
    let mut plan = plan.clone();
    let masked = plan.mask_beats(gone);
    plan.register_decay_slots(gone);
    plan.compact_slots(gone);
    (plan, masked)
}

/// Each candidate pair ±Ω by both its beats' lab vectors.
fn pair_of(lab: &[i32]) -> [Vec<i32>; 2] {
    [lab.to_vec(), lab.iter().map(|x| -x).collect()]
}

/// B5–B12 on the new path (spec 12 §0): the atoms, the folded blocks, the draft, the drop in two steps (beats, then
/// K's sideband parts; `drop::factor` on the point fold's counted work at the structure point, times the nodes per
/// step), the re-formed plan, its structure (B9) and its layout (B10). The candidates' Y on the reach's boxes over the
/// draft's columns (B7, `Reach::boxes`; `sup_norms_plan`): per pair ±Ω and per K sideband part, each sorted by Y
/// ascending. Work: the reach, the drafts and the prefixes' point folds.
#[allow(clippy::too_many_arguments)]
fn fold_path(
    scene: &Scene,
    atom: &Atom,
    tweezer: &Tweezer,
    frame: &Floquet,
    p: &Retained,
    reach: &Reach,
    account: &Account,
    duration: f64,
    per_step: f64,
) -> Result<(FoldPath, Work), String> {
    let mut work = Work::default();
    // B2–B3: δ_max from the kinematics, J_tw from the tweezer's powers.
    let kinematics = crate::tables::Kinematics::of(scene, reach.kappa_escape);
    let terms = tweezer.powers(kinematics.delta_max)?;
    let atoms: Arc<Atoms> = Atoms::of(scene, atom, tweezer, frame, terms);
    let blocks: Blocks = FoldPlan::blocks(&atoms, frame, p);
    let absorbed = scene.light().field.beams().iter().map(|b| b.wave_number).fold(0.0, f64::max);
    // The structure point's node work of a plan: trap centre, at rest, t = 0.
    let node_work = |plan: &FoldPlan, gone: &[Vec<i32>]| -> Result<f64, String> {
        let layout = Arc::new(layout_of_plan(plan, absorbed, gone, None));
        let mut node = crate::node::flat::Node::template(&layout);
        let mut buf = FoldScratch::default();
        Ok(point_into(plan, None, scene, [0.0; 3], [0.0; 3], 0.0, Making::default(), None, &mut buf, &mut node)?.0)
    };
    let (draft, w) = FoldPlan::draft(scene, atoms.clone(), frame, blocks.clone(), reach);
    work += w;
    // B7 on the draft's columns, and the candidates' Y (spec §3).
    let (boxes, w) = Reach::boxes(&kinematics, &draft.blocks, &draft.reach_columns(scene))?;
    work += w;
    let (beats, parts, w) = sup_norms_plan(&draft, &kinematics, &boxes);
    work += w;
    let (beats, parts) = (&beats[..], &parts[..]);
    let gone_of = |q: usize| -> Vec<Vec<i32>> { beats[..q].iter().flat_map(|b| pair_of(&b.0)).collect() };
    // Step 1: the beats.
    let mut best = (f64::INFINITY, 0usize);
    let mut y = 0.0;
    for q in 0..=beats.len() {
        if q > 0 {
            y += beats[q - 1].1;
        }
        let gone = gone_of(q);
        let (plan, _) = settled(&draft, &gone);
        let w = node_work(&plan, &gone)?;
        work += Work(w);
        let measure = w * per_step * factor(account, y, duration, 1.0);
        if measure < best.0 {
            best = (measure, q);
        }
    }
    let gone_beats = gone_of(best.1);
    let y_beats: f64 = beats[..best.1].iter().map(|b| b.1).sum();
    // Step 2: K's sideband parts, on top of the beats dropped.
    let mut best_parts = (f64::INFINITY, 0usize);
    let mut y = y_beats;
    for q in 0..=parts.len() {
        if q > 0 {
            y += parts[q - 1].1;
        }
        let gone: Vec<[i64; 2]> = parts[..q].iter().map(|x| x.0).collect();
        let (plan, w) = FoldPlan::reform(scene, atoms.clone(), frame, &blocks, &gone, reach);
        work += w;
        let (plan, _) = settled(&plan, &gone_beats);
        let w = node_work(&plan, &gone_beats)?;
        work += Work(w);
        let measure = w * per_step * factor(account, y, duration, 1.0);
        if measure < best_parts.0 {
            best_parts = (measure, q);
        }
    }
    let gone_parts: Vec<[i64; 2]> = parts[..best_parts.1].iter().map(|x| x.0).collect();
    let (plan, w) = FoldPlan::reform(scene, atoms, frame, &blocks, &gone_parts, reach);
    work += w;
    let (plan, masked) = settled(&plan, &gone_beats);
    let layout = Arc::new(layout_of_plan(&plan, absorbed, &gone_beats, None));
    let plan = Arc::new(plan);
    let dropped = DropBound {
        prefix: (0..best.1).chain(beats.len()..beats.len() + best_parts.1).collect(),
        y: y_beats + parts[..best_parts.1].iter().map(|x| x.1).sum::<f64>(),
        beats: gone_beats,
        parts: gone_parts,
    };
    let (mut structure, w) = Structure::of_plan(plan.clone(), frame, dropped, &masked);
    work += w;
    structure.hbar_over_mass = scene.hbar_over_mass();
    Ok((FoldPath { plan, layout, structure, absorbed }, work))
}

/// B13 on the new path (spec §6.2, §6.4): the second-order terms chosen on the structure point's node of the unsplit
/// layout (trap centre, at rest, t = 0; τ_mem `memory` there), the split's targets laid, the plan regrouped by part
/// and the layout laid again with them. Precondition: `split.split`. Work: the structure point's node and the choice.
fn split_path(path: &mut FoldPath, split: &mut Split, scene: &Scene, memory: &dyn Fn(&Node) -> f64, duration: f64) -> Result<Work, String> {
    let mut node = crate::node::flat::Node::template(&path.layout);
    let mut buf = FoldScratch::default();
    let mut work = point_into(&path.plan, None, scene, [0.0; 3], [0.0; 3], 0.0, Making::default(), None, &mut buf, &mut node)?;
    let tau = memory(&node);
    let (folded, w) = second_order_flat(split, &node, tau, duration);
    split.folded = folded.clone();
    work += w;
    let gone = path.structure.dropped_bound.beats.clone();
    let mut plan = (*path.plan).clone();
    let cells = lay_split(split, &mut plan, &folded, &gone);
    path.layout = Arc::new(layout_of_plan(&plan, path.absorbed, &gone, Some(LayoutSplit { parts: &split.layout.parts, cells: &cells })));
    // The products' and dressings' slots enter Ĝ(t): beats the step reads by node slot (spec §1).
    path.structure.set_beats(&path.layout.beats);
    path.plan = Arc::new(plan);
    Ok(work)
}

/// K = Σ_g θ_g·k_g over the generators (a beam's wave vector, the carrier's zero), α's coordinate by its exact
/// rational combination of the generators, α = Σ_g p_g·ω_g/d (`Floquet::alpha`): k_α = Σ_g p_g·k_g/d.
fn frame_wave(scene: &Scene, frame: &Floquet, theta: &[i64]) -> Vec3 {
    let beams = scene.light().field.beams();
    let wave = |g: usize| -> Vec3 {
        if g >= beams.len() {
            return [0.0; 3];
        }
        let b = &beams[g];
        let norm = (b.direction[0].powi(2) + b.direction[1].powi(2) + b.direction[2].powi(2)).sqrt();
        std::array::from_fn(|i| b.wave_number * b.direction[i] / norm)
    };
    let generators = beams.len() + 1;
    let mut k = [0.0; 3];
    for (g, &c) in theta.iter().enumerate() {
        if c == 0 {
            continue;
        }
        if g < generators {
            let w = wave(g);
            for i in 0..3 {
                k[i] += c as f64 * w[i];
            }
        } else if let Some((p, d)) = &frame.alpha {
            for (h, &ph) in p.iter().enumerate() {
                let w = wave(h);
                for i in 0..3 {
                    k[i] += c as f64 * ph as f64 * w[i] / *d as f64;
                }
            }
        }
    }
    k
}

impl Model {
    /// The model of P: structure, fold, reach, drop tier and split (`02_pipeline.md` step 5); no tables yet -- every
    /// node the point fold until `buy_tables` (`13_node.md` §2.3: the tables are bought on the run's own walked
    /// momenta and intensities, which only a walk gives). Precondition: `tweezer` the scene's full reference;
    /// `model_errors` the selection's readings for the drop tier, per reading (target E_l, A_l, whether it is the
    /// temperature) as `DropBound::choose` reads them (none before the selection: nothing dropped); `duration` the
    /// run's length T (µs, the last output time); `memory` the selection's `paths::memory_at` on a node with the
    /// structure's exact blocks (its exact fold's τ_mem), which the split's second-order prior
    /// reads at the structure point (`12_structure_fold.md` §6.4; passed in, motion-model cannot depend on
    /// motion-select). Guarantee: the drop tier and the split chosen by their own rules (the drop with held share 1).
    /// Work: the parts' work summed.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        scene: Arc<Scene>,
        atom: Arc<Atom>,
        tweezer: Arc<Tweezer>,
        p: Retained,
        model_errors: Option<&[(f64, f64, bool)]>,
        duration: f64,
        memory: &dyn Fn(&Node, &[Vec<usize>]) -> f64,
    ) -> Result<(Model, Work), String> {
        let frame = Floquet::choose(&scene, &tweezer.energies());
        let (mut structure, mut work) = Structure::of(&tweezer, &frame, &p)?;
        let (mut rs, w) = Rs::of(tweezer.clone(), &structure, &p)?;
        work += w;
        let (mut reach, w) = Reach::of(&rs, structure.draft().kappa_escape)?;
        work += w;
        // The drop tier, beats and K's sideband parts alike (spec 12 §3), at the selection's readings, or before the
        // selection at the targets with no model error yet.
        let before = [(POPULATION_TARGET, 0.0, false), (TEMPERATURE_TARGET, 0.0, true)];
        let readings: &[(f64, f64, bool)] = model_errors.unwrap_or(&before);
        {
            let (candidates, w) = DropBound::sup_norms(&structure, &reach);
            work += w;
            // The work per step with the first k candidates dropped: the slots it carries (n² `COMPLEX` each), and per
            // fold segment its elements' contraction (value and slope, two terms) and per block its spectrum.
            let n = p.states.len() as f64;
            let plan = &structure.draft().plan;
            let block_work = |b: usize| -> f64 {
                let d = plan.blocks[b].states.len() as f64;
                let elements: usize = plan.segments.iter().filter(|s| s.block == b).map(|s| s.rows * s.cols).sum();
                4.0 * COMPLEX * elements as f64 + 10.0 * d * d * d * COMPLEX
            };
            let slots = structure.beats.len() as f64;
            let mut current = slots * n * n * COMPLEX + (0..plan.blocks.len()).map(block_work).sum::<f64>();
            let mut per_prefix = vec![current];
            for &(c, _) in &candidates {
                match c {
                    DropCandidate::Beat(k) => {
                        let minus: Vec<i32> = structure.beats[k].coordinates.iter().map(|x| -x).collect();
                        let gone = if structure.beats.iter().any(|b| b.coordinates == minus) && minus != structure.beats[k].coordinates { 2.0 } else { 1.0 };
                        current -= gone * n * n * COMPLEX;
                    }
                    DropCandidate::Part(b) => current -= block_work(b),
                }
                per_prefix.push(current.max(0.0));
            }
            let sups: Vec<f64> = candidates.iter().map(|c| c.1).collect();
            let bound = DropBound::choose(&sups, &per_prefix, readings, duration, ORDER, 1.0);
            if std::env::var("ZLC_DROPDIAG").is_ok() {
                let mut y = 0.0;
                let rows: Vec<String> = candidates.iter().map(|(c, v)| { y += v; format!("{c:?} sup {v:.3e} (Y {y:.3e}, D(T) {:.3e})", 0.5 * (2.0 * y * duration).exp_m1()) }).collect();
                eprintln!("DROPDIAG n {} T {duration} us: {} candidates: {:?}; chosen prefix {:?} y {:.3e}", p.states.len(), candidates.len(), rows, bound.prefix, bound.y);
            }
            if !bound.prefix.is_empty() {
                structure = structure.dropping(&candidates, bound);
                let (r, w) = Rs::of(tweezer.clone(), &structure, &p)?;
                work += w;
                rs = r;
                let (r, w) = Reach::of(&rs, structure.draft().kappa_escape)?;
                work += w;
                reach = r;
            } else {
                structure.dropped_bound = bound;
            }
        }
        let account = Account {
            population: readings.iter().filter(|r| !r.2).map(|r| r.1).fold(0.0, f64::max),
            temperature: readings.iter().filter(|r| r.2).map(|r| r.1).fold(0.0, f64::max),
        };
        let per_step = if p.states.len() > GROUND { 3.0 } else { 1.0 };
        let (mut path, w) = fold_path(&scene, &atom, &tweezer, &frame, &p, &reach, &account, duration, per_step)?;
        work += w;
        // The split's certificate on the reach (the old path's boxes until `Reach::boxes` reads the fold's columns).
        let (mut split, w) = certify(&structure, &reach);
        work += w;
        let classes_of = |layout: &NodeLayout| -> Vec<Class> { layout.classes.iter().map(|c| c.class.clone()).collect() };
        if split.split {
            let blocks = structure.blocks.clone();
            work += split_path(&mut path, &mut split, &scene, &|node: &Node| memory(node, &blocks), duration)?;
        }
        let FoldPath { plan: fold, layout, structure, .. } = path;
        let (spectra, w) = SpectralTables::of(&fold, &atom);
        work += w;
        let spectra = Arc::new(spectra);
        let plan = None;
        let classes = classes_of(&layout);
        let kinematics = Kinematics::of(&scene, reach.kappa_escape);
        let directions: Vec<Vec3> = scene.light().field.beams().iter().map(|b| {
            let norm = (b.direction[0].powi(2) + b.direction[1].powi(2) + b.direction[2].powi(2)).sqrt();
            b.direction.map(|x| x / norm)
        }).collect();
        let clusters: Vec<Cluster> = atom.clusters.iter().filter(|c| c.states.iter().all(|s| p.states.binary_search(s).is_ok())).cloned().collect();
        let state_frames: Vec<Vec<i64>> = p.states.iter().map(|&s| frame.states[s].clone()).collect();
        let state_waves: Vec<Vec3> = state_frames.iter().map(|theta| frame_wave(&scene, &frame, theta)).collect();
        let id = Arc::new(ModelId::new());
        let member_spread = fold.member_spread_bound(kinematics.kappa_escape);
        Ok((Model { scene, atom, tweezer, p, structure, rs, split, plan, kinematics, member_spread, account, duration, classes, directions, reach, clusters, frame, state_frames, state_waves, fold, layout, spectra, id }, work))
    }
    /// What the tables' purchase and read take of the model (`tables::ModelSide`), handed to `f`.
    fn with_side<R>(&self, f: impl FnOnce(&ModelSide) -> R) -> R {
        let point = |r: Vec3, kappa: Vec3| FoldPoint::of(&self.fold, &self.scene, r, kappa, 0.0).0;
        let y = self.structure.dropped_bound.y;
        let factor = |whole: [f64; 2]| {
            let account = Account { population: self.account.population + whole[0], temperature: self.account.temperature + whole[1] };
            crate::structure::factor(&account, y, self.duration, 1.0)
        };
        let side = ModelSide {
            fold: &self.fold,
            layout: &self.layout,
            kinematics: &self.kinematics,
            directions: &self.directions,
            point: &point,
            factor: &factor,
            spectra: Some(&self.spectra),
            member_spread: self.member_spread,
            split: if self.split.split { Some(&self.split) } else { None },
        };
        f(&side)
    }
    /// Buys the tables (`13_node.md` §2.4, C1–C12) on the scout's walk: its nodes' rms momentum and least tweezer
    /// intensity share (`Walked`). Until then (and where they cannot be bought within the targets) the model's nodes
    /// are the point fold's, exact. A fold that fails while buying is the model's failure. Work: the purchase's.
    pub fn buy(&mut self, walked: &Walked) -> Result<Work, String> {
        let clock = motion_core::trace::on().then(std::time::Instant::now);
        let (plan, work) = self.with_side(|side| buy_tables(side, walked))?;
        self.plan = plan;
        motion_core::trace::line("tables", || {
            let what = self.plan.as_ref().map_or_else(|| "none bought: the point fold".to_string(), |p| p.describe());
            format!("{what}; work {:.3e}; {:.2} s", work.0, clock.map_or(0.0, |c| c.elapsed().as_secs_f64()))
        });
        Ok(work)
    }
    /// The node at (r, κ, t) from the model's pool (spec 13 §8, §9): off the tables, or the point fold where they
    /// refuse (counted) or were not bought. Guarantee: the split applied when the model splits. Work: `Node::work()`.
    pub fn node(&self, r: Vec3, kappa: Vec3, t: f64, making: Making) -> Result<NodeRef, String> {
        let counting = crate::limit_a_counters::on();
        let t0 = counting.then(std::time::Instant::now);
        if let Some(tables) = &self.plan {
            let (point, w) = FoldPoint::of(&self.fold, &self.scene, r, kappa, t);
            if let Ok(mut node) = self.with_side(|side| table_node(&self.id, side, tables, &point, making)) {
                node.work += w;
                if let Some(t0) = t0 {
                    crate::limit_a_counters::node(0, making.lift, making.probes.any(), t0.elapsed().as_nanos() as u64);
                }
                return Ok(node);
            }
        }
        let made = self.point_node(r, kappa, t, making);
        if let Some(t0) = t0 {
            crate::limit_a_counters::node(1, making.lift, making.probes.any(), t0.elapsed().as_nanos() as u64);
        }
        made
    }
    /// The point fold's node at (r, κ, t) on the new path (spec 12 §7): a node from the model's pool,
    /// filled by `fold::point_into` with this thread's `FoldScratch`; split in place where the model splits (B13,
    /// `split_into_flat`, the decay made after the dressing). Work: `Node::work()`.
    pub fn point_node(&self, r: Vec3, kappa: Vec3, t: f64, making: Making) -> Result<NodeRef, String> {
        let mut node = take_node(&self.id, &self.layout);
        with_buffers(self.id.id, |b| {
            let any = b.fold.get_or_insert_with(|| Box::new(FoldScratch::default()));
            let scratch = any.downcast_mut::<FoldScratch>().expect("the fold's scratch");
            point_into(&self.fold, Some(&self.spectra), &self.scene, r, kappa, t, making, Some(&self.split), scratch, &mut node)
        })?;
        Ok(node)
    }
    /// The old path's point node (the legacy fold), for the tests that compare the two paths.
    #[cfg(test)]
    pub(crate) fn legacy_point_node(&self, r: &Vec3, kappa: &Vec3, t: f64) -> Result<crate::node::LegacyNode, String> {
        let (mut node, _) = self.rs.point(r, kappa, t)?;
        if self.split.split {
            crate::split::split_into(&mut node, &self.split);
        }
        Ok(node)
    }
    /// The fold's plan (B8–B12), which the tables buy on (`Plan::buy`).
    pub fn fold_plan(&self) -> &Arc<FoldPlan> {
        &self.fold
    }
    /// The folded blocks' s tables (§7.5).
    pub fn spectra(&self) -> &SpectralTables {
        &self.spectra
    }
    /// The blocks the s table refused on this thread's point folds of the model so far (x ≥ 1 or a failed read).
    pub fn point_refusals(&self) -> u64 {
        with_buffers(self.id.id, |b| b.fold.as_mut().and_then(|f| f.downcast_mut::<FoldScratch>()).map_or(0, |f| f.refusals))
    }
    /// The node layout (B10).
    pub fn layout(&self) -> &Arc<NodeLayout> {
        &self.layout
    }
    /// Per state of P −f(θ_s), the rest slot's diagonal frame term (rad/µs; `13_node.md` §8 D12).
    pub fn frame_diagonal(&self) -> &[f64] {
        &self.fold.frame_diagonal
    }
    /// The reach bound (`Plan::reach`).
    pub fn reach(&self) -> &Reach {
        &self.reach
    }
    /// The bought tables, whose `record()` the run record reads (shares, the term pair, the refusals, beyond); None
    /// where they could not be bought within the targets (every node then the point fold).
    pub fn tables(&self) -> Option<&Plan> {
        self.plan.as_deref()
    }
    /// The photon classes (the layout's).
    pub fn classes(&self) -> &[Class] {
        &self.classes
    }
    /// The explicit clusters of P: the atom's clusters whose states P holds.
    pub fn clusters(&self) -> &[Cluster] {
        &self.clusters
    }
    /// P.
    pub fn retained(&self) -> &Retained {
        &self.p
    }
    /// Whether P holds an excited state (an explicit model: three nodes a step, K_f on its nodes).
    pub fn is_explicit(&self) -> bool {
        self.p.states.len() > GROUND
    }
    /// The structure (B9–B13): its beats are the slots of the nodes `node` and `point_node` give (`layout().beats`;
    /// the step's Doppler frame and bandwidth bound index the beats by node slot).
    pub fn structure(&self) -> &Structure {
        &self.structure
    }
    pub fn split(&self) -> &Split {
        &self.split
    }
    pub fn scene(&self) -> &Arc<Scene> {
        &self.scene
    }
    pub fn atom(&self) -> &Arc<Atom> {
        &self.atom
    }
    /// The tweezer fold's `still`, for the scene's potentials.
    pub fn depths(&self) -> Depths {
        self.tweezer.still()
    }
    /// The floquet frame the model is in (`Floquet::choose` on the tweezer reference's energies).
    pub fn frame(&self) -> &Floquet {
        &self.frame
    }
    /// P's states' frame vectors θ_s (over the generators, then α), in P's order: ψ_s = e^{−i f(θ_s) t}·x_s.
    pub fn state_frames(&self) -> &[Vec<i64>] {
        &self.state_frames
    }
    /// P's states' frame wave vectors K_s = Σ_g θ_s,g·k_g (rad/µm), in P's order: the step's Doppler frame reads
    /// K_s·v, the one place it is made.
    pub fn state_waves(&self) -> &[Vec3] {
        &self.state_waves
    }
    /// The other light's smooth light shift of the populations at r, its second-order expansion (skeleton-added:
    /// `running_potential`, which the reported trap adds to the trap light's potential, `11_atom_scene.md` §4.2). The
    /// shift of ground state g is the point fold's rest diagonal Re Ĝ₀_gg at rest less the bare level, the frame and
    /// the trap light's s·Re S_gg (and their gradients); the value and gradient are the node's, the Hessian the
    /// central difference of the gradient at h = u^{1/3}/max k_l (relative error O(u^{2/3}); for the reported trap
    /// alone). Precondition: `populations` the GROUND ground populations. Work: seven point folds, counted.
    pub fn running_potential(&self, r: &Vec3, populations: &[f64]) -> Result<(Quadratic, Work), String> {
        let plan = &self.rs.plan;
        let n = plan.kept.len();
        let light = self.scene.light();
        let tw = &light.field.beams()[light.trap_beam];
        let shift = |at: &Vec3| -> Result<(f64, Vec3, Work), String> {
            let (node, w) = self.rs.point(at, &[0.0; 3], 0.0)?;
            let (a, _) = tw.amplitude(at);
            let s = a.a.re * a.a.re + a.a.im * a.a.im;
            let ds: [f64; 3] = std::array::from_fn(|i| 2.0 * (a.a.conj() * a.gradient[i]).re);
            let g0 = node.generator(0);
            let mut value = 0.0;
            let mut gradient = [0.0; 3];
            for (g, &p) in populations.iter().enumerate().take(GROUND) {
                let state = plan.kept[g];
                value += p * (g0[g * n + g].re - plan.energy[state] - plan.frame_diagonal[state] - s * plan.slope[state]);
                for i in 0..3 {
                    gradient[i] += p * (node.gradient(i, 0)[g * n + g].re - ds[i] * plan.slope[state]);
                }
            }
            Ok((value, gradient, w))
        };
        let (value, gradient, mut work) = shift(r)?;
        let k = light.field.beams().iter().map(|b| b.wave_number).fold(0.0, f64::max);
        let h = UNIT_ROUNDOFF.cbrt() / k;
        let mut hessian = [[0.0; 3]; 3];
        for j in 0..3 {
            let mut plus = *r;
            let mut minus = *r;
            plus[j] += h;
            minus[j] -= h;
            let (_, gp, w1) = shift(&plus)?;
            let (_, gm, w2) = shift(&minus)?;
            work += w1 + w2;
            for i in 0..3 {
                hessian[i][j] = (gp[i] - gm[i]) / (2.0 * h);
            }
        }
        // The exact Hessian is symmetric: the difference's two halves averaged.
        for i in 0..3 {
            for j in (i + 1)..3 {
                let m = 0.5 * (hessian[i][j] + hessian[j][i]);
                hessian[i][j] = m;
                hessian[j][i] = m;
            }
        }
        Ok((Quadratic { value, gradient, hessian }, work))
    }
}

#[cfg(test)]
pub(crate) mod tests;
