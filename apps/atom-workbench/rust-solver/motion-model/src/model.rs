//! The run model of one P (spec `13_node.md` §7; `02_pipeline.md` step 5): the structure, the fold, the split and
//! the tables, built once and read-only. The spec names `Model` and its methods in §7 without a
//! file of its own.
//!
//! The build, in order: the frame on the tweezer reference's static energies (`Floquet::choose`); the structure
//! (`Structure::of`); the fold (`Rs::of`); the reach (`Reach::of`); the drop tier at the targets with no model error
//! (A_l = 0: the rows' model error is read after the build, motion-solve `model_error.rs`) (`DropBound::sup_norms`,
//! `choose`) and the fold again on the dropped structure; the split on the fold's plan (`split` module: the reach over
//! the plan's own columns, its certificate, every beat with elements between parts folded, the targets laid);
//! the tables (`Plan::buy`). Every node the model gives, table or point fold, is split in place where the model
//! splits (`split_into_flat`).

use motion_core::larger;
use motion_core::parts::{self, Part};
use crate::fold::{frame_wave, generator_waves, point_into, SpectralTables, Atoms, Blocks, FoldPlan, FoldPoint, FoldScratch, Rs, Tweezer};
use crate::node::flat::{take_node, with_buffers, Making, ModelId, NodeLayout, NodeRef};
use crate::structure::{factor, layout_of_plan, sup_norms_plan, Account, LayoutSplit, TemperatureScale};
use crate::node::Class;
use crate::split::{certify, lay_split, Split};
use crate::structure::{DropBound, DropCandidate, Retained, Structure};
use crate::tables::{buy_tables, table_node, Kinematics, ModelSide, Plan, Reach, Walked};
use motion_atom::{Atom, Cluster, Depths, Floquet, Quadratic, Scene, GROUND};
use motion_core::units::{ORDER, POPULATION_TARGET, TEMPERATURE_TARGET, UNIT_ROUNDOFF};
use motion_core::{Vec3, Work, COMPLEX};
use std::sync::Arc;

thread_local! {
    /// The table road's point on this thread (`Model::node`, `FoldPoint::of_into`) and its beams' amplitudes' work area,
    /// kept from node to node (no allocation once grown). No number carries from one node to the next.
    #[allow(clippy::type_complexity)]
    static TABLE_POINT: std::cell::RefCell<(FoldPoint, Vec<Option<(motion_core::C64, [motion_core::C64; 3])>>)> = std::cell::RefCell::new((FoldPoint::default(), Vec::new()));
}

/// Tables bought and not yet attached (`Model::purchase`, `Model::attach`).
pub struct Purchase {
    plan: Option<Arc<Plan>>,
    work: Work,
    /// The purchase's wall seconds, for the trace line alone.
    seconds: f64,
}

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
    /// The tables bought, the latest first (`Model::buy`): a node is read off the first that reads its point, the
    /// point fold where none does (none bought within the targets: every node the point fold).
    plans: Vec<Arc<Plan>>,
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
    let terms = tweezer.powers(kinematics.delta_max);
    let atoms: Arc<Atoms> = Atoms::of(scene, atom, tweezer, frame, terms);
    let blocks: Blocks = FoldPlan::blocks(&atoms, frame, p);
    let absorbed = scene.light().field.beams().iter().map(|b| b.wave_number).fold(0.0, larger);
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

/// B13 on the new path (spec §6; `split` module): the reach's boxes over the plan's own columns (B7, the boxes the
/// drop read on the draft's), the certificate on them, and where it splits every beat with elements between parts
/// folded, the targets laid on the plan's own slots, the layout laid again with the parts. `state_waves` per state of
/// P its wave vector. The elements outside the groups that are small are taken as zero first, not folded: the drop's
/// third step, on the drop's account (`account`, `duration`, `per_step` as `fold_path`'s), their sizes added to the
/// drop's Y (`Structure::dropped_bound`).
/// Work: the reach, the certificate and the prefixes' point folds.
fn split_path(path: &mut FoldPath, scene: &Scene, kinematics: &Kinematics, state_waves: &[Vec3], (account, duration, per_step): (&Account, f64, f64)) -> Result<(Split, Work), String> {
    let mut work = Work::default();
    let gone = path.structure.dropped_bound.beats.clone();
    let (reach, w) = Reach::boxes(kinematics, &path.plan.blocks, &path.plan.reach_columns(scene))?;
    work += w;
    let (split, _, w) = certify(&path.plan, &path.structure, state_waves, kinematics, &reach, scene.hbar_over_mass());
    work += w;
    if !split.split {
        return Ok((split, work));
    }
    // The split with the first q candidates taken as zero, laid: its plan, its layout and the structure point's node
    // work (trap centre, at rest, t = 0; the drop's own measure, `fold_path`).
    let candidates = split.small_candidates(&path.plan.beats);
    let (draft, absorbed) = (path.plan.clone(), path.absorbed);
    let laid = |q: usize| -> Result<(Split, FoldPlan, Arc<NodeLayout>, f64), String> {
        let mut split = split.clone();
        for (elements, _) in &candidates[..q] {
            split.take_small(elements);
        }
        let mut plan = (*draft).clone();
        let folded: Vec<usize> = split.cells.keys().copied().collect();
        let cells = lay_split(&mut split, &mut plan, &folded, &gone, state_waves, scene.hbar_over_mass());
        let layout = Arc::new(layout_of_plan(&plan, absorbed, &gone, Some(LayoutSplit { parts: &split.part, cells: &cells })));
        let mut node = crate::node::flat::Node::template(&layout);
        let mut buf = FoldScratch::default();
        let w = point_into(&plan, None, scene, [0.0; 3], [0.0; 3], 0.0, Making::default(), Some(&split), &mut buf, &mut node)?.0;
        Ok((split, plan, layout, w))
    };
    // The small elements (the rule's first step; spec 12 §6.1): on top of the beats and parts dropped, the folded
    // elements by size ascending while the drop's account has room -- the same measure as the drop's two steps, the
    // node's work times the W factor at the Y so far. None taken where the account has no room at all.
    let mut y = path.structure.dropped_bound.y;
    let mut best: Option<(f64, f64, (Split, FoldPlan, Arc<NodeLayout>, f64))> = None;
    for q in 0..=candidates.len() {
        if q > 0 {
            y += candidates[q - 1].1;
        }
        let w_factor = factor(account, y, duration, 1.0);
        if q > 0 && !w_factor.is_finite() {
            break;
        }
        let l = laid(q)?;
        work += Work(l.3);
        let measure = l.3 * per_step * w_factor;
        // Strictly less: a tie keeps the shorter prefix.
        if best.as_ref().is_none_or(|b| measure < b.0) {
            best = Some((measure, y, l));
        }
    }
    let (_, y, (mut split, plan, layout, node_work)) = best.expect("the prefix of none is always laid");
    // The diffusion's L·S (the same first step, on the same measure): read dressed, the step sums the turned
    // elements and S on the state each step; read on L alone, every node books the element left out in its x_T --
    // the structure point's as the run's share of the temperature's account.
    {
        let mut plain = split.clone();
        plain.layout.plain_diffusion = true;
        let mut node = crate::node::flat::Node::template(&layout);
        let mut buf = FoldScratch::default();
        work += Work(point_into(&plan, None, scene, [0.0; 3], [0.0; 3], 0.0, Making::default(), Some(&plain), &mut buf, &mut node)?.0);
        let share = node.deviation()[1];
        let entries: usize = split.layout.folded.iter().map(|f| f.1.len()).sum();
        let dressing = COMPLEX * (6.0 * f64::from(split.layout.turned) + 4.0 * entries as f64);
        let dressed = (node_work + dressing) * per_step * factor(account, y, duration, 1.0);
        let left_out = node_work * per_step * factor(&Account { temperature: account.temperature + share, ..*account }, y, duration, 1.0);
        if left_out < dressed {
            plain.record.diffusion_share = share;
            split = plain;
        }
    }
    path.structure.dropped_bound.y = y;
    path.layout = layout;
    // The decay's slots enter Ĝ(t): beats the step reads by node slot (spec §1).
    path.structure.set_beats(&path.layout.beats);
    path.plan = Arc::new(plan);
    Ok((split, work))
}

/// The floor of T's target that needs no reading (`TemperatureScale::floor`): the least zero point ħω̄/2k_B of P's
/// ground states' trap-light wells, each found by `Scene::trap` as the set-up's prepared wells are (motion-solve
/// setup.rs). The reported trap's reference state is among them; the other light's smooth shift, which the reported
/// trap adds, is left out: the floor prices the drop's choice, the ledger books T on the reported trap's own. A ground
/// state whose well holds no atom gives none; where none holds, the search's reason refuses. Work: the searches'.
fn zero_point_floor(scene: &Scene, tweezer: &Tweezer, p: &Retained) -> Result<(f64, Work), String> {
    let depths = tweezer.still();
    let mut work = Work::default();
    let mut floor = f64::INFINITY;
    let mut refusal: Option<String> = None;
    for &g in p.states.iter().filter(|&&s| s < GROUND) {
        let well = |r: &Vec3| -> (Quadratic, Work) {
            let (q, w) = scene.trap_potential(&depths, r);
            (q[g], w)
        };
        match scene.trap(&well) {
            Ok((trap, w)) => {
                work += w;
                floor = floor.min(motion_core::units::zero_point(trap.frequencies));
            }
            Err(e) => {
                refusal.get_or_insert(e);
            }
        }
    }
    if floor.is_finite() {
        Ok((floor, work))
    } else {
        Err(refusal.unwrap_or_else(|| "P 没有基态：温度目标的下限读不出".to_string()))
    }
}

impl Model {
    /// The model of P: structure, fold, reach, drop tier and split (`02_pipeline.md` step 5); no tables yet -- every
    /// node the point fold until `buy_tables` (`13_node.md` §2.3: the tables are bought on the run's own walked
    /// momenta and intensities, which only a walk gives). Precondition: `tweezer` the scene's full reference;
    /// `duration` the run's length T (µs, the last output time). Guarantee: the drop tier and the split chosen by their
    /// own rules (the drop with held share 1); the split's error left to the run's model-error reading (`split`
    /// module), the norm of its products on dropped beats in the drop's Y. Work: the parts' work summed.
    pub fn build(scene: Arc<Scene>, atom: Arc<Atom>, tweezer: Arc<Tweezer>, p: Retained, duration: f64) -> Result<(Model, Work), String> {
        Self::build_as(scene, atom, tweezer, p, duration, true)
    }
    /// The same model not split, whatever the certificate would say: every element between parts kept. The reference
    /// the fold's error is read against (motion-solve `model_error.rs`); it walks no trajectory. Precondition,
    /// guarantee and work: `build`'s, less the split.
    pub fn build_whole(scene: Arc<Scene>, atom: Arc<Atom>, tweezer: Arc<Tweezer>, p: Retained, duration: f64) -> Result<(Model, Work), String> {
        Self::build_as(scene, atom, tweezer, p, duration, false)
    }
    fn build_as(scene: Arc<Scene>, atom: Arc<Atom>, tweezer: Arc<Tweezer>, p: Retained, duration: f64, splitting: bool) -> Result<(Model, Work), String> {
        let frame = Floquet::choose(&scene, &tweezer.energies());
        let (mut structure, mut work) = Structure::of(&tweezer, &frame, &p)?;
        let (mut rs, w) = Rs::of(tweezer.clone(), &structure, &p)?;
        work += w;
        let (mut reach, w) = Reach::of(&rs, structure.draft().kappa_escape)?;
        work += w;
        // The drop tier, beats and K's sideband parts alike (spec 12 §3), at the targets (target E_l, model error A_l
        // none, whether it is the temperature: `DropBound::choose`); T priced as the ledger books it
        // (`TemperatureScale`): K_max at the escape momentum, against the floor of T's target.
        let readings = [(POPULATION_TARGET, 0.0, false), (TEMPERATURE_TARGET, 0.0, true)];
        let (floor, w) = zero_point_floor(&scene, &tweezer, &p)?;
        work += w;
        let scale = TemperatureScale { kinetic: 0.5 * scene.hbar_over_mass() * structure.draft().kappa_escape.powi(2), floor };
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
            let bound = DropBound::choose(&sups, &per_prefix, &readings, duration, ORDER, 1.0, &scale);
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
            population: readings.iter().filter(|r| !r.2).map(|r| r.1).fold(0.0, larger),
            temperature: readings.iter().filter(|r| r.2).map(|r| r.1).fold(0.0, larger),
            scale,
        };
        let per_step = if p.states.len() > GROUND { 3.0 } else { 1.0 };
        let (mut path, w) = fold_path(&scene, &atom, &tweezer, &frame, &p, &reach, &account, duration, per_step)?;
        work += w;
        let kinematics = Kinematics::of(&scene, reach.kappa_escape);
        let state_frames: Vec<Vec<i64>> = p.states.iter().map(|&s| frame.states[s].clone()).collect();
        let waves = generator_waves(&scene);
        let state_waves: Vec<Vec3> = state_frames.iter().map(|theta| frame_wave(&waves, frame.alpha.as_ref(), theta)).collect();
        debug_assert_eq!(path.plan.k, p.states, "P is the plan's K");
        let (split, w) = if splitting { split_path(&mut path, &scene, &kinematics, &state_waves, (&account, duration, per_step))? } else { (Split::refused("不拆的参照".into()), Work::default()) };
        work += w;
        let classes_of = |layout: &NodeLayout| -> Vec<Class> { layout.classes.iter().map(|c| c.class.clone()).collect() };
        let FoldPath { plan: fold, layout, structure, .. } = path;
        let (spectra, w) = SpectralTables::of(&fold, &atom);
        work += w;
        let spectra = Arc::new(spectra);
        let plans = Vec::new();
        let classes = classes_of(&layout);
        let directions: Vec<Vec3> = scene.light().field.beams().iter().map(|b| {
            let norm = (b.direction[0].powi(2) + b.direction[1].powi(2) + b.direction[2].powi(2)).sqrt();
            b.direction.map(|x| x / norm)
        }).collect();
        let clusters: Vec<Cluster> = atom.clusters.iter().filter(|c| c.states.iter().all(|s| p.states.binary_search(s).is_ok())).cloned().collect();
        let id = Arc::new(ModelId::new());
        let member_spread = fold.member_spread_bound(kinematics.kappa_escape);
        Ok((Model { scene, atom, tweezer, p, structure, rs, split, plans, kinematics, member_spread, account, duration, classes, directions, reach, clusters, frame, state_frames, state_waves, fold, layout, spectra, id }, work))
    }
    /// What the tables' purchase and read take of the model (`tables::ModelSide`), handed to `f`.
    fn with_side<R>(&self, f: impl FnOnce(&ModelSide) -> R) -> R {
        let point = |r: Vec3, kappa: Vec3| FoldPoint::of(&self.fold, &self.scene, r, kappa, 0.0).0;
        let y = self.structure.dropped_bound.y;
        let factor = |whole: [f64; 2]| {
            let account = Account { population: self.account.population + whole[0], temperature: self.account.temperature + whole[1] + self.split.record.diffusion_share, ..self.account };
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
    /// Buys tables (`13_node.md` §2.4, C1–C12) on a walk: its nodes' rms momentum and least tweezer intensity share
    /// (`Walked`; the scout's, or `Walked::bound` before any is walked). The tables bought before stay behind the new
    /// ones: a node the new ones refuse -- below their least s, the walk's -- is read off the earlier ones (`node`).
    /// Until any is bought (and where none can be within the targets) the model's nodes are the point fold's, exact. A
    /// fold that fails while buying is `Err` with its reason, the model's tables left as they were (the solve goes on
    /// with them, FINAL §2.3). Work: the purchase's.
    pub fn buy(&mut self, walked: &Walked) -> Result<Work, String> {
        let bought = self.purchase(walked)?;
        Ok(self.attach(bought))
    }
    /// `buy` in its two halves: the purchase, which reads the model alone (so anything else that reads it, the reported
    /// trap, runs beside it), and `attach`, which puts the tables in front. `buy` is the two in a row.
    pub fn purchase(&self, walked: &Walked) -> Result<Purchase, String> {
        let clock = motion_core::trace::on().then(std::time::Instant::now);
        let (plan, work) = self.with_side(|side| buy_tables(side, walked))?;
        Ok(Purchase { plan, work, seconds: clock.map_or(0.0, |c| c.elapsed().as_secs_f64()) })
    }
    /// The purchase's tables put in front of those bought before (`buy`). Work: the purchase's.
    pub fn attach(&mut self, bought: Purchase) -> Work {
        let Purchase { plan, work, seconds } = bought;
        let any = plan.is_some();
        if let Some(p) = plan {
            self.plans.insert(0, p);
        }
        motion_core::trace::line("tables", || {
            let what = if any { self.plans[0].describe() } else { "none bought".to_string() };
            format!("{what}; work {:.3e}; {seconds:.2} s", work.0)
        });
        work
    }
    /// The node at (r, κ, t) from the model's pool (spec 13 §8, §9): off the first tables, the latest bought first,
    /// that read its point (each refusal counted), or the point fold where all refuse or none were bought. Guarantee: the split applied when the model splits; with
    /// `Making::lift_beside` the lift, its tail and bound the lift alone's at this point (on the tables made in the
    /// same pass, `tables::read::lift_beside`; on the point fold the lift alone's own node, its lift handed over).
    /// Work: `Node::work()`.
    pub fn node(&self, r: Vec3, kappa: Vec3, t: f64, making: Making) -> Result<NodeRef, String> {
        let _step = crate::lean::StepNode::enter(making.lean);
        // The parts (`motion_core::parts`): per beam, the table's lookup, the point fold where it refused.
        let t0 = parts::now();
        if !self.plans.is_empty() {
            let (looked, w, t2) = TABLE_POINT.with(|kept| {
                let (point, amps) = &mut *kept.borrow_mut();
                let w = FoldPoint::of_into(&self.fold, &self.scene, r, kappa, t, point, amps);
                let t1 = parts::mark(Part::Beams, t0);
                let looked = self.with_side(|side| self.plans.iter().enumerate().find_map(|(i, tables)| table_node(&self.id, side, tables, i, point, making).ok()));
                (looked, w, parts::mark(Part::TableNode, t1))
            });
            if let Some(mut node) = looked {
                node.work += w;
                return Ok(node);
            }
            let made = self.point_node_beside(r, kappa, t, making);
            parts::mark(Part::PointFold, t2);
            return made;
        }
        let made = self.point_node_beside(r, kappa, t, making);
        parts::mark(Part::PointFold, t0);
        made
    }
    /// The point fold's node with `Making::lift_beside` honoured: the node without it, and the lift, its tail and
    /// work from the lift alone's own node at the point (`Making::lift_only`, off the tables the full lifted node).
    fn point_node_beside(&self, r: Vec3, kappa: Vec3, t: f64, making: Making) -> Result<NodeRef, String> {
        if !making.lift_beside {
            return self.point_node(r, kappa, t, making);
        }
        let mut node = self.point_node(r, kappa, t, Making { lift_beside: false, ..making })?;
        let alone = self.point_node(r, kappa, t, Making { lift: true, lift_only: true, ..Making::default() })?;
        node.lift.clone_from(&alone.lift);
        node.lift_tail = alone.lift_tail;
        node.work += alone.work;
        Ok(node)
    }
    /// The point fold's node at (r, κ, t) on the new path (spec 12 §7): a node from the model's pool,
    /// filled by `fold::point_into` with this thread's `FoldScratch`; split in place where the model splits (B13,
    /// `split_into_flat`, the decay made after the dressing). Work: `Node::work()`.
    pub fn point_node(&self, r: Vec3, kappa: Vec3, t: f64, making: Making) -> Result<NodeRef, String> {
        let mut node = take_node(&self.id, &self.layout);
        with_buffers(&self.id, |b| {
            let any = b.fold.get_or_insert_with(|| Box::new(FoldScratch::default()));
            let scratch = any.downcast_mut::<FoldScratch>().expect("the fold's scratch");
            point_into(&self.fold, Some(&self.spectra), &self.scene, r, kappa, t, making, Some(&self.split), scratch, &mut node)
        })?;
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
    /// The latest tables bought; None where none could be bought within the targets (every node then the point fold).
    pub fn tables(&self) -> Option<&Plan> {
        self.plans.first().map(|p| &**p)
    }
    /// Every table bought, the latest first, the order a node reads them in; each one's `record()` the run record
    /// reads (its cover, shares, the term pair, the refusals, beyond).
    pub fn all_tables(&self) -> &[Arc<Plan>] {
        &self.plans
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
    /// P's states' frame vectors on the beats' axes (`Beat::coordinates`, the slots' lab map `fold::Slots::lab_of`),
    /// in P's order: the element (s, s′) of a density matrix turns in the laboratory at the frequency of
    /// lab(θ_s) − lab(θ_s′) plus its own beat's. Reader: the long-time mean of an atom held at the focus
    /// (`motion_step::Average`), which keeps the elements that do not turn. Work: none counted (once per run).
    pub fn state_lab_frames(&self) -> Vec<Vec<i32>> {
        let slots = crate::fold::Slots::of(&self.scene, &self.frame);
        self.state_frames.iter().map(|theta| slots.lab_of(theta)).collect()
    }
    /// P's states' frame wave vectors K_s = Σ_g θ_s,g·k_g (rad/µm), in P's order: the step's Doppler frame reads
    /// K_s·v, the one place it is made.
    pub fn state_waves(&self) -> &[Vec3] {
        &self.state_waves
    }
    /// The other light's smooth light shift of the populations at r, its second-order expansion (read by
    /// the reported trap, which adds it to the trap light's potential, `11_atom_scene.md` §4.2). The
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
        let k = light.field.beams().iter().map(|b| b.wave_number).fold(0.0, larger);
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
