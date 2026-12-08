//! One step A(τ/2)·B(τ)·A(τ/2) (spec `14_step.md` §1–§8; FINAL_8state_pipeline §2.4; the `step` module of
//! `03_engineering.md` §1, owner of the judgement "一步是否被拒" (`Step::attempt`), `20_ownership.md` §2).
//!
//! The step on G (one node a step): the reference's half flow to (r_h, κ_h) (`reference.rs`); the middle node at
//! (r_h, κ_h, t_m); the path's momentum κ_p = κ_h + Δκ/2 predicted from the force on the start state at the middle node,
//! its velocity v = (ħ/m)κ_p for the Doppler frame; the propagation B on [0, τ] by the known-frequency kernel
//! (`kernel.rs`; its closed form where no term stays on its nodes) in pieces split at the jumps,
//! with the photons (`photon.rs`) and the loss after each jump; the diffusion on the middle state (`noise.rs`) through
//! the trajectory's Brownian increment (`brownian.rs`); the second half flow. A step depends on its own inputs alone, no
//! state across steps (`01_principles.md` §3.8).

use motion_core::larger;
use motion_core::parts::{self, Part};
use crate::brownian::Brownian;
use crate::domain::{fastest_decay, resolved};
use crate::kernel::{Kernel, StepIn};
use crate::noise::{diffusion, factor, spreading, through};
use crate::pattern::Pattern;
use crate::photon::{emit, lines_of, ChannelLayout, LINES};
use crate::reference::Reference;
use motion_atom::{Depths, Quadratic, GROUND};
use motion_core::{Purpose, Stream, Vec3, Work, C64, COMPLEX, ELEMENTARY};
use motion_model::{Making, Model, Node, Walked};

/// A jump's time is found to this share of the step, and a piece that ends this close to the step's end ends it
/// (dimensionless). Basis: 4500 u, above the root finder's round-off on a log-norm of order one, and eight orders below
/// the kernel's tolerance (`units::KERNEL_TOLERANCE`), so the time it moves (≤ 10⁻¹²·τ per jump) books nothing.
const JUMP_TIME: f64 = 1e-12;

/// The scheme's own refusal of a step (spec §9): the step is halved; refused down to the time's round-off, the
/// trajectory fails.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused {
    /// The step's start (µs).
    pub t: f64,
    /// Why, in English for the run record.
    pub reason: String,
}

/// Why a step gave no result: refused by the scheme, or a number failed in it (a node, the kernel's block
/// decomposition, a photon's draw). Either way the caller halves the step (FINAL §2.4, `trajectory.rs`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StepError {
    /// Refused, with the work the attempt spent before the refusal.
    Refused(Refused, Work),
    /// A node, the kernel's block decomposition or a photon's draw gave no number.
    Failed(String),
}

/// A trajectory's state (r, κ, ψ) at t (spec intro of `14_step.md`): between steps.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// The time (µs).
    pub t: f64,
    /// Position (µm) and wave number (1/µm).
    pub r: Vec3,
    pub kappa: Vec3,
    /// ψ, the cluster's state between two jumps, on P, in the node's frame (`motion_model::Node`), normalized.
    pub psi: Vec<C64>,
    /// The jumps so far (the next one draws `Jump(jumps)`).
    pub jumps: u64,
    /// The survival law 𝓛 since the last jump (ln of the norm the law gives).
    pub log_norm: f64,
}

impl State {
    /// ψ unnormalized as the survival law gives it: ψ·e^{𝓛/2}, its squared norm the survival e^{𝓛} since the last
    /// jump. Work: n `COMPLEX` and one `ELEMENTARY`.
    pub fn unnormalized(&self) -> Vec<C64> {
        let scale = (0.5 * self.log_norm).exp();
        self.psi.iter().map(|c| c.scale(scale)).collect()
    }
}

/// A bystander's reading inside a step: the time and the shown rows there, what the trajectory reads (`Run::read`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Bystander {
    pub t: f64,
    pub rows: Vec<f64>,
    /// The bound on each shown row by the lift's tail (`Ctx::rows`).
    pub lifted: f64,
    /// The photons this step emitted before the reading, per line (`photon::LINES`).
    pub photons: [u32; LINES],
}

/// One step of length τ on a model (spec §1–§8).
#[derive(Clone, Debug)]
pub struct Step {
    /// τ (µs).
    pub tau: f64,
    /// The kernel's tolerance b (`kernel::StepIn::tol`), a relative accuracy (dimensionless): where the kernel stops
    /// (its points and the room for the terms it drops); the deviation books what the kernel's bounds reach at the
    /// points taken, not b; the trajectory gives `units::KERNEL_TOLERANCE` (FINAL §2.10).
    pub tol: f64,
}

/// The step's in-step path the readings and windows take (spec §9): the reference flow from the start with the
/// step's momentum change spread as a constant force.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Path {
    pub reference: Reference,
    pub t0: f64,
    pub tau: f64,
    pub r0: Vec3,
    pub kappa0: Vec3,
    /// The step's momentum change over τ (1/µm/µs).
    pub drive: Vec3,
    /// The diffusion's factor Λ and the step's increment ΔW (for a reading's bridge, `Place(t)`).
    pub factor: [[f64; 3]; 3],
    pub increment: Vec3,
    /// The step's first moment ΔZ about its middle (√µs·µs), with ΔW the exact bridge's conditions.
    pub moment: Vec3,
    pub hbar_over_mass: f64,
}

impl Path {
    /// (r, κ) at t ∈ [t0, t0 + τ] on the smooth path. Work: a flow's.
    pub fn at(&self, t: f64) -> (Vec3, Vec3, Work) {
        self.reference.driven(&self.r0, &self.kappa0, t - self.t0, self.hbar_over_mass, &self.drive)
    }
}

/// What one step did.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stepped {
    /// The largest node deviation times the step, added to ∫x dt: (x_pop, x_T)·τ.
    pub deviation: (f64, f64),
    /// Whether the domain stopped it ("unresolved"): the state is kept as it was.
    pub unresolved: bool,
    /// Lost at a jump at this time (µs): the state is the jump's.
    pub lost: Option<f64>,
    /// The readings inside the step.
    pub readings: Vec<Bystander>,
    /// The emitted photons' wave numbers.
    pub photons: Vec<f64>,
    /// The emitted photons per line (`photon::LINES`; a photon on neither line not among them).
    pub lines: [u32; LINES],
    /// The step's node noted (`Walked::note`: its κ and tweezer intensity share s; `13_node.md` §2.3).
    pub walked: Walked,
    pub path: Option<Path>,
    pub work: Work,
}

/// What a run fixes once for its steps: the model's layout, the frame vectors, the reference state, the streams.
pub(crate) struct Context<'m> {
    pub model: &'m Model,
    pub hbar_over_mass: f64,
    pub depths: Depths,
    /// The reference state's ground populations (V_ref's weights).
    pub reference: [f64; GROUND],
    /// Per P state its frame wave vector K_s (rad/µm, `Model::state_waves`), the Doppler frame's K_s·v.
    pub waves: Vec<Vec3>,
    /// The decomposition's blocks (the split's parts when split, else the structure's exact blocks).
    pub blocks: Vec<Vec<usize>>,
    /// The domain's fastest decay (1/µs).
    pub limit: f64,
    /// The channels' layout (`photon::ChannelLayout`), made once a run.
    pub channels: ChannelLayout,
    /// A split model's channels (`photon::StateChannels`), made once a run; none where the model does not split.
    pub(crate) state_channels: Option<crate::photon::StateChannels>,
    /// Per photon class the line its photons are counted on (`photon::lines_of`), made once a run.
    pub lines: Vec<Option<usize>>,
    /// The blocks as the sums and forms read them (`kick::Pattern`).
    pub pattern: Pattern,
    pub seed: u64,
    pub trajectory: u64,
}

impl<'m> Context<'m> {
    /// The context of a model for one trajectory. Work: none counted (set-up).
    pub fn of(model: &'m Model, seed: u64, trajectory: u64, state: usize) -> Context<'m> {
        let scene = model.scene();
        let structure = model.structure();
        let waves = model.state_waves().to_vec();
        let split = model.split();
        let blocks = split.blocks(structure);
        let pattern = Pattern::of(&blocks, model.retained().states.len());
        let mut reference = [0.0; GROUND];
        reference[state.min(GROUND - 1)] = 1.0;
        Context {
            model,
            hbar_over_mass: scene.hbar_over_mass(),
            depths: model.depths(),
            reference,
            waves,
            blocks,
            limit: fastest_decay(&model.atom().emission, GROUND),
            channels: ChannelLayout::of(model.layout(), model.split()),
            state_channels: crate::photon::StateChannels::of(model.layout(), model.split()),
            lines: lines_of(model.classes(), model.atom()),
            pattern,
            seed,
            trajectory,
        }
    }

    /// The ground populations of a state on P, Σ = 1: P's states below GROUND in the model basis (the loss energy's
    /// weights; the lift's folded excited share is not a ground population). Work: 4n.
    pub fn ground_populations(&self, x: &[C64]) -> [f64; GROUND] {
        let mut rows = vec![0.0; GROUND];
        for (p, &s) in self.model.retained().states.iter().enumerate() {
            if s < GROUND {
                rows[s] = x[p].norm_sqr();
            }
        }
        ground_populations(&rows)
    }

    /// V_ref's expansion at r: Σ_g p_g W_g. Work: `trap_potential`'s + 13·GROUND.
    pub fn potential(&self, r: &Vec3) -> (Quadratic, Work) {
        let (w, work) = self.model.scene().trap_potential(&self.depths, r);
        let mut q = Quadratic::default();
        for (g, p) in self.reference.iter().enumerate() {
            if *p == 0.0 {
                continue;
            }
            q.value += p * w[g].value;
            for a in 0..3 {
                q.gradient[a] += p * w[g].gradient[a];
                for b in 0..3 {
                    q.hessian[a][b] += p * w[g].hessian[a][b];
                }
            }
        }
        (q, Work(work.0 + 13.0 * GROUND as f64))
    }

    /// The shown rows of x (spec 14 §9; 13 §1 `lift`) over x's own norm ‖x‖² = Σ_p|x_p|²: P's states |x_p|²/‖x‖², the
    /// folded states Q (the fold plan's `q`, the lift's rows in their order) |(Lx)_q|²/‖x‖², the reading step's middle
    /// node's. P's rows sum to 1, all to the reading's weight w = T/‖x‖² ≥ 1 (T = ‖x‖² + ‖Lx‖²): the reading is the
    /// diagonal of M·yy†·M†, y = x/‖x‖, M = [1; L] -- linear in yy†, so the estimators' ratio of means is the
    /// ensemble's own (`motion_stats::estimate`, FINAL §2.6), whatever the photons' polarization basis.
    /// Precondition: the node made with the lift (a reading step's lean node with the lift beside it,
    /// `Making::lift_beside`: the lift alone's at the same point); without a lift Q's rows are zero and w = 1.
    /// With them the bound the lift's tail ε (`Node::lift_tail`, per element) puts on the reading: |δ(Lx)_q| ≤
    /// d = ε·Σ_p|x_p|, so a Q row moves by δr_q ≤ (2|(Lx)_q| + d)·d/‖x‖² and the weight by Σ_q δr_q; the bound taken is
    /// max_q δr_q + Σ_q δr_q (P's rows δr = 0), what a ratio of means over weights ≥ 1 moves by per reading
    /// (`Reading::lifted`). Zero without the lift. Work: n_Q·n `COMPLEX` + 4·32, with the lift n + 8·n_Q more.
    pub fn rows(&self, node: &Node, x: &[C64]) -> (Vec<f64>, f64, Work) {
        let retained = &self.model.retained().states;
        let mut rows = vec![0.0; motion_atom::STATES];
        for (p, &s) in retained.iter().enumerate() {
            rows[s] = x[p].norm_sqr();
        }
        let norm: f64 = retained.iter().map(|&s| rows[s]).sum();
        let mut work = 4.0 * motion_atom::STATES as f64;
        // the largest and the summed Q row moves (unnormalized)
        let (mut most, mut whole) = (0.0f64, 0.0f64);
        if let Some(lift) = node.lift() {
            let n = x.len();
            let d = node.lift_tail() * x.iter().map(|c| c.norm_sqr().sqrt()).sum::<f64>();
            // The lift's rows are the fold plan's Q states, in its order (`FoldPlan::q`).
            let folded = &self.model.fold_plan().q;
            let lifted = folded.len().min(lift.len() / n.max(1));
            for (q, &s) in folded.iter().enumerate().take(lifted) {
                let a = (0..n).fold(C64::ZERO, |acc, p| acc.mul_add(lift[q * n + p], x[p]));
                rows[s] = a.norm_sqr();
                let moved = (2.0 * a.norm_sqr().sqrt() + d) * d;
                most = larger(most, moved);
                whole += moved;
            }
            work += COMPLEX * lift.len() as f64 + (n + 8 * lifted) as f64;
        }
        for r in rows.iter_mut() {
            *r /= norm;
        }
        (rows, (most + whole) / norm, Work(work))
    }
}

/// The ground populations of shown rows, normalized to Σ = 1 (the loss energy's weights).
pub(crate) fn ground_populations(rows: &[f64]) -> [f64; GROUND] {
    let total: f64 = rows[..GROUND].iter().sum();
    std::array::from_fn(|g| if total > 0.0 { rows[g] / total } else { 1.0 / GROUND as f64 })
}

thread_local! {
    /// The step's kernel on this thread (`kernel::Kernel`). Its buffers are reused step after step, sized by the step
    /// at hand; no number carries from one step to the next.
    static KERNELS: std::cell::RefCell<Kernel> = std::cell::RefCell::new(Kernel::default());
    /// The lists the step makes for its kernel (`Prelude`), kept on this thread from step to step.
    static PRELUDE: std::cell::RefCell<Prelude> = std::cell::RefCell::new(Prelude::default());
}

/// What the step makes for its kernel's input (`StepIn`), kept on the thread so that a step allocates none of it once
/// the lists have grown to the model's size: the beats and their phases at the middle, the slots used and active, the
/// states' Doppler shifts, the slots' rates, x(0), G₀ + diag(Doppler), the kernel's two lists of borrowed slots
/// (empty between steps, `retyped`), and the blocks x(0) occupies with each state's membership. Each is cleared and written in full by the step: no number carries over. A step
/// that ends early (refused, unresolved, failed) leaves it empty, and the next allocates again.
#[derive(Default)]
struct Prelude {
    beats: Vec<f64>,
    at_middle: Vec<C64>,
    used: Vec<usize>,
    doppler: Vec<f64>,
    nu: Vec<f64>,
    x0: Vec<C64>,
    active: Vec<usize>,
    g0: Vec<C64>,
    gk: Vec<(&'static [C64], f64, C64)>,
    grads: Vec<[&'static [C64]; 3]>,
    occupied: Vec<Vec<usize>>,
    inside: Vec<bool>,
}

/// An emptied list's allocation as a list of another element type of the same size and alignment: the slices it will
/// borrow live only through one step, the allocation from step to step. The in-place collect keeps the allocation
/// (where it could not, it allocates, and nothing else changes).
fn retyped<T, U>(mut v: Vec<T>) -> Vec<U> {
    v.clear();
    v.into_iter().map(|_| -> U { unreachable!("an emptied list has no element") }).collect()
}

impl Step {
    /// One step from `state` (spec §1–§8; judgement "一步是否被拒"). Precondition: `brownian` the trajectory's paths;
    /// `stops` the reading times in (t, t + τ]. Guarantee: second order; self-reversible in its conservative part; the
    /// readings bystanders that change nothing; `Refused` by the scheme's own conditions alone (the reference's fixed
    /// point, a state that is no number); `Failed` where the model gives no number or the kernel's block decomposition
    /// fails (the state as it came). On success the state is the step's end, or the lost jump's moment, or unchanged
    /// when unresolved. Work: the parts' counted work.
    pub(crate) fn attempt(&self, ctx: &Context, state: &mut State, brownian: &mut Brownian, stops: &[f64]) -> Result<Stepped, StepError> {
        let saved = state.clone();
        crate::kernel::take_kernel_failure();
        let t0 = parts::now();
        let r = self.attempt_kernel(ctx, state, brownian, stops);
        parts::mark(Part::Attempt, t0);
        if let Some(why) = crate::kernel::take_kernel_failure() {
            *state = saved;
            return Err(StepError::Failed(why));
        }
        r
    }

    /// The step by the known-frequency kernel (`kernel.rs`): the reference's half flow, the middle node, the predicted
    /// path momentum and its Doppler frame; the propagation on [0, τ] in pieces split at the jumps -- the kernel's one
    /// walk over the step (its closed form where no term stays on the nodes), every piece read from it by its nodes'
    /// partial weights and after a jump the same walk carried from the new state (`Kernel::restart`), whatever the
    /// sizes and whether the step reads or not; the photons; the diffusion in one pass over the middle node's jump elements on the middle state; the Brownian increment and the second
    /// half flow.
    fn attempt_kernel(&self, ctx: &Context, state: &mut State, brownian: &mut Brownian, stops: &[f64]) -> Result<Stepped, StepError> {
        let (tau, model, hm) = (self.tau, ctx.model, ctx.hbar_over_mass);
        let (half, t0) = (0.5 * tau, state.t);
        let tm = t0 + half;
        let refuse = |reason: String| StepError::Refused(Refused { t: t0, reason }, Work(0.0));
        let tol = self.tol;
        let mut tp = parts::now();
        // A: the reference, the middle node, the prediction, the frame.
        let (reference, (rh, kh), w_ref) = Reference::at(&|p| ctx.potential(p), &state.r, &state.kappa, half, hm).map_err(|(e, _)| refuse(e))?;
        tp = parts::mark(Part::ReferenceFlow, tp);
        // The counted work (the product's units: `COMPLEX` a complex multiply-add) and the kernel's own error
        // ∫ (relative) ds over the step's pieces, booked as the node deviation is (`deviation`).
        let mut work = w_ref.0;
        let mut kernel_err = 0.0f64;
        // The step's node is the lean one (`Making::lean`), the same whether the step reads or not (FINAL §2.5: the
        // readings are bystanders); every other node of the process is the full one. A reading step takes the lift
        // beside it, at the same point (`Making::lift_beside`): the lift alone's (LIMIT_A §4.3), what the shown rows
        // read, made on the point's numbers the node made already.
        let mid = model.node(rh, kh, tm, Making { lean: true, lift_beside: !stops.is_empty(), ..Making::default() }).map_err(StepError::Failed)?;
        work += mid.work().0;
        tp = parts::mark(Part::Node, tp);
        let (n, slots) = (mid.dimension(), mid.beats().len());
        let Prelude { mut beats, mut at_middle, mut used, doppler: mut state_doppler, mut nu, x0: mut x_start, mut active, mut g0, gk: gk_list, grads: grads_list, mut occupied, mut inside } = PRELUDE.with(|p| std::mem::take(&mut *p.borrow_mut()));
        beats.clear();
        beats.extend(mid.beats().iter().map(|b| b.value));
        at_middle.clear();
        at_middle.extend(beats.iter().map(|b| C64::cis(-b * tm)));
        let norm0: f64 = state.psi.iter().map(|c| c.norm_sqr()).sum();
        let reference_gradient = reference.force_at(&rh);
        // The slots with any number at this node (the rest are empty in the model's structure).
        let nonzero = |m: &[C64]| m.iter().any(|z| *z != C64::ZERO);
        // and the active ones (k > 0 with a generator or gradient number), each slot's matrices scanned once: those
        // with a gradient number first (`kicked` of them, in slot order), then those with a generator number alone --
        // the kick's slots are the first ones (`StepIn::grads`): a slot whose gradient is all zero adds nothing to the
        // kick and takes no kick entry
        used.clear();
        active.clear();
        let mut kicked = 0;
        for k in 0..slots {
            let pushes = (0..3).any(|i| nonzero(mid.gradient(i, k)));
            let moves = pushes || nonzero(mid.generator(k));
            if k == 0 || moves || nonzero(mid.decay(k)) {
                used.push(k);
            }
            if k > 0 && pushes {
                active.insert(kicked, k);
                kicked += 1;
            } else if k > 0 && moves {
                active.push(k);
            }
        }
        // per axis Σ_k over the used slots in their order, the three axes' forms side by side
        let mut f = [0.0f64; 3];
        for &k in &used {
            let forms = ctx.pattern.form3([mid.gradient(0, k), mid.gradient(1, k), mid.gradient(2, k)], &state.psi);
            for (fi, form) in f.iter_mut().zip(forms) {
                *fi += (at_middle[k] * form).re;
            }
        }
        let predicted: [f64; 3] = std::array::from_fn(|i| tau * (-f[i] / norm0 + reference_gradient[i]));
        work += 3.0 * used.len() as f64 * COMPLEX * (n * n + n) as f64 + slots as f64 * ELEMENTARY;
        let elements: usize = mid.classes().iter().flat_map(|c| c.components.iter()).map(|c| c.entries.len()).sum();
        let gathered_n = mid.classes().iter().map(|c| c.components.len()).sum::<usize>();
        let jump_work = 4.0 * COMPLEX * elements as f64 + COMPLEX * (n * n) as f64 * gathered_n as f64 * 4.0 + 9.0 * COMPLEX * n as f64 + 2.0 * (3.0 * ELEMENTARY + 30.0) + 12.0 * n as f64 + 2.0 * ELEMENTARY;
        let kp: Vec3 = std::array::from_fn(|a| kh[a] + 0.5 * predicted[a]);
        let v: Vec3 = kp.map(|k| hm * k);
        state_doppler.clear();
        state_doppler.extend(ctx.waves.iter().map(|k| k[0] * v[0] + k[1] * v[1] + k[2] * v[2]));
        // ν_k = Ω_k − K_k·v: in the Doppler frame a slot's elements turn at its wave vector along the path (`Beat::wave`)
        nu.clear();
        nu.extend(mid.beats().iter().map(|b| b.value - (b.wave[0] * v[0] + b.wave[1] * v[1] + b.wave[2] * v[2])));
        let to_x = |psi: &[C64], s: f64| -> Vec<C64> { psi.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(-d * tau * s)).collect() };
        let to_psi = |x: &[C64], s: f64| -> Vec<C64> { x.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(d * tau * s)).collect() };
        let x0 = to_x(&state.psi, -0.5);
        let phase = |k: usize, u: f64| at_middle[k] * C64::cis(-nu[k] * tau * u);
        let (intensity, _) = model.scene().light().intensity_share(&rh);
        let mut walked = Walked::default();
        walked.note(&mid.kappa, intensity);
        let split = model.split();
        let certificate = split.split.then_some(split.certificate.as_slice());
        let start_hazard = {
            let norm: f64 = x0.iter().map(|c| c.norm_sqr()).sum();
            let mut h = 0.0;
            for &k in &used {
                h += (phase(k, -0.5) * ctx.pattern.form(mid.decay(k), &x0)).re;
            }
            h / norm
        };
        if !resolved(ctx.limit, certificate, start_hazard, intensity, &kh) {
            return Ok(Stepped { deviation: (0.0, 0.0), unresolved: true, lost: None, readings: Vec::new(), photons: Vec::new(), lines: [0; LINES], walked, path: None, work: Work(work) });
        }
        // B: the kernel on [0, τ] in pieces split at the jumps.
        g0.clear();
        g0.extend_from_slice(mid.generator(0));
        for (s, d) in state_doppler.iter().enumerate() {
            g0[s * n + s] += C64::real(*d);
        }
        let mut grads: Vec<[&[C64]; 3]> = retyped(grads_list);
        grads.push([mid.gradient(0, 0), mid.gradient(1, 0), mid.gradient(2, 0)]);
        for &k in &active[..kicked] {
            grads.push([mid.gradient(0, k), mid.gradient(1, k), mid.gradient(2, k)]);
        }
        // The kernel's one input for the whole step: [0, τ] from the step's start state, the slots' phases at s = 0.
        // Its decomposition, term table and walk (`Kernel::walk`); its pieces are read from the one walk in absolute
        // time, after each jump the walk carried from the new state (`Kernel::restart`). Where no term stays on the
        // nodes (no active slot, or every entry off) the walk is the closed form: y constant, every state and norm exact.
        x_start.clear();
        x_start.extend_from_slice(&x0);
        let mut gk: Vec<(&[C64], f64, C64)> = retyped(gk_list);
        gk.extend(active.iter().map(|&k| (mid.generator(k), nu[k], phase(k, -0.5))));
        // The blocks x(0) occupies. No generator, slot or form couples two blocks (the blocks are the generator's
        // connected parts), so a block whose amplitudes are all exactly zero stays so until a jump, and adds nothing to
        // the state, the law, the kick or the account: the walk goes on the occupied blocks alone. A jump into another
        // block lays the walk on every block from x(0) again, as the step would have from its start, and goes on from
        // there (below).
        inside.clear();
        inside.resize(n, false);
        let mut taken = 0;
        for b in &ctx.blocks {
            if b.iter().any(|&p| x_start[p] != C64::ZERO) {
                for &p in b {
                    inside[p] = true;
                }
                if taken == occupied.len() {
                    occupied.push(Vec::new());
                }
                occupied[taken].clear();
                occupied[taken].extend_from_slice(b);
                taken += 1;
            }
        }
        let mut partial = taken < ctx.blocks.len();
        let mut whole_in = StepIn { n, blocks: if partial { &occupied[..taken] } else { &ctx.blocks }, g0: &g0, gk, grads, tau, x0: &x_start, tol };
        // the set-up ends where the kernel begins: its decomposition and walk are their own parts, not the set-up's
        tp = parts::mark(Part::SetUp, tp);
        let points = KERNELS.with(|kk| {
            let kern = &mut *kk.borrow_mut();
            kern.decompose(&whole_in);
            kern.terms(&whole_in);
            tp = parts::mark(Part::Decomposition, tp);
            kern.walk(&whole_in);
            tp = parts::mark(Part::CoupledKernel, tp);
            kern.points
        });
        let cubes: usize = ctx.blocks.iter().map(|b| b.len().pow(3)).sum();
        // the decomposition, the couplings W·G_k·V (2·m_b³ per slot) and the forms and columns (9·m_b³ per slot); the
        // walk's nodes
        work += 8.0 * (n * n * n) as f64 * COMPLEX + ((2 * active.len() + 9 * whole_in.grads.len()) * cubes) as f64 * COMPLEX;
        work += (points.max(1) * (whole_in.gk.len() + 4) * n * n) as f64 * COMPLEX;
        let mut stream = Stream::new(ctx.seed, Purpose::Jump(state.jumps), ctx.trajectory);
        let mut log_threshold = stream.uniform().ln();
        let (mut s_a, mut x_a, mut law_a) = (0.0f64, x0, state.log_norm);
        let (mut kick_sum, mut jump_kick, mut photons) = ([0.0f64; 3], [0.0f64; 3], Vec::new());
        // the photons per line so far in the step: a reading takes the count before it (its piece's jump comes after)
        let mut lines = [0u32; LINES];
        let mut x_mid: Option<Vec<C64>> = None;
        let mut readings = Vec::new();
        let fraction = |t: f64| (t - tm) / tau;
        let mut next_stop = 0usize;
        let mut buf: Vec<C64> = Vec::with_capacity(n);
        tp = parts::mark(Part::SetUp, tp);
        // as many pieces as the step has jumps (≈ 1 + R·τ for a jump rate R): each jump moves the time on, or the step
        // is refused (below)
        loop {
            parts::mark(Part::SetUp, tp);
            let outcome = KERNELS.with(|kk| {
                let mut q = parts::now();
                let mut kk = kk.borrow_mut();
                let kern = &mut *kk;
                // the centres' phase back: x (the step's frame) = x̃·e^{−ics}
                let back = |centre: &[f64], x: &mut Vec<C64>, s: f64| {
                    for (p, c) in x.iter_mut().enumerate() {
                        *c = *c * C64::cis(-centre[p] * s);
                    }
                };
                if s_a > 0.0 {
                    if partial && x_a.iter().zip(&inside).any(|(c, &i)| !i && *c != C64::ZERO) {
                        whole_in.blocks = &ctx.blocks;
                        partial = false;
                        kern.decompose(&whole_in);
                        kern.terms(&whole_in);
                        kern.walk(&whole_in);
                    }
                    let xk: Vec<C64> = x_a.iter().enumerate().map(|(p, c)| *c * C64::cis(kern.centre[p] * s_a)).collect();
                    kern.restart(&whole_in, s_a, &xk);
                    q = parts::mark(Part::Remainder, q);
                    // per stored node a gap's advance with its Ω₂ -- seven block mat-vecs -- and the node's state and ρ̂:
                    // nine n² complex multiply-adds; or the walk laid again on [s_a, τ] (`Kernel::restart`)
                    work += (kern.restart_units * n * n) as f64 * COMPLEX;
                }
                let target = log_threshold - law_a;
                let jump = kern.jump_time(&whole_in, target, JUMP_TIME * tau);
                q = parts::mark(Part::JumpSearch, q);
                let end = jump.unwrap_or(tau);
                kern.sums_on(&whole_in, s_a, end);
                q = parts::mark(Part::Kick, q);
                let centre = kern.centre[..n].to_vec();
                // the readings (their shown rows) and the middle inside [s_a, end]
                let mut reads: Vec<(Vec<f64>, f64)> = Vec::new();
                while next_stop < stops.len() {
                    let u = fraction(stops[next_stop]);
                    let s = ((u + 0.5) * tau).max(s_a);
                    if s > end {
                        break;
                    }
                    kern.x_at(&whole_in, s, &mut buf);
                    back(&centre, &mut buf, s);
                    q = parts::mark(Part::StatesAt, q);
                    let (rows, lifted, _) = ctx.rows(&mid, &buf);
                    reads.push((rows, lifted));
                    q = parts::mark(Part::Readings, q);
                    next_stop += 1;
                }
                let mut xm = None;
                if x_mid.is_none() && half <= end {
                    kern.x_at(&whole_in, half, &mut buf);
                    let mut x = buf.clone();
                    back(&centre, &mut x, half);
                    xm = Some(x);
                }
                let law = kern.x_at(&whole_in, end, &mut buf);
                // every piece its own account, a rate times its own length: the terms off the nodes by their bounds
                // (`booked`, true for any state, so the same before and after a jump) and the slots left out (over
                // the norm at the piece's start, taken to its end by e^{−ln N/2}); the rule's own bound at the points
                // it took (`Kernel::rule`, ≤ b: b chose the points, the account takes what they reach); and the rests
                // of the walk it reads (the walk from the step's start, or the walk again after the jump)
                let rest = if s_a == 0.0 { kern.walk_err } else { kern.rem_err };
                let off = kern.booked + kern.off_booked * (-0.5 * law).exp();
                kernel_err += (off + kern.rule + rest) * (end - s_a);
                let mut x = buf.clone();
                back(&centre, &mut x, end);
                parts::mark(Part::StatesAt, q);
                (jump.map(|e| e - s_a), kern.kick, law, x, reads, xm)
            });
            tp = parts::now();
            let (jump, k_part, law_part, x_end, reads, xm) = outcome;
            if xm.is_some() {
                x_mid = xm;
            }
            for (rows, lifted) in reads {
                readings.push(Bystander { t: stops[readings.len()], rows, lifted, photons: lines });
            }
            tp = parts::mark(Part::Readings, tp);
            for a in 0..3 {
                kick_sum[a] += k_part[a];
            }
            if !x_end.iter().all(|c| c.re.is_finite() && c.im.is_finite()) {
                return Err(refuse("传播后的内态不是数".into()));
            }
            let Some(sj) = jump else {
                law_a += law_part;
                x_a = x_end;
                break;
            };
            let u = (s_a + sj) / tau - 0.5;
            let ph: Vec<C64> = (0..slots).map(|k| phase(k, u)).collect();
            // The photon from the channels at the jump, on the jump's own stream (renewed after the jump).
            let (photon, _) = emit(&ctx.channels, mid.jumps(), &ph, model.classes(), model.atom().lab_map(), &x_end, &mut stream, ctx.state_channels.as_ref().zip(mid.split_s()).map(|(c, s)| (c, s.0, s.1))).map_err(StepError::Failed)?;
            for a in 0..3 {
                jump_kick[a] += photon.recoil[a] + photon.absorbed[a];
            }
            photons.push(photon.wave_number);
            if let Some(line) = ctx.lines[photon.class] {
                lines[line] += 1;
            }
            work += jump_work;
            state.jumps += 1;
            stream = Stream::new(ctx.seed, Purpose::Jump(state.jumps), ctx.trajectory);
            log_threshold = stream.uniform().ln();
            x_a = photon.state;
            law_a = 0.0;
            if !(s_a + sj > s_a) {
                return Err(refuse("跳的时刻没有向前".into()));
            }
            s_a += sj;
            let at_jump: Vec3 = std::array::from_fn(|a| kh[a] + jump_kick[a]);
            let (loss, _) = model.scene().loss_energy(&ctx.depths, &rh, &at_jump, &ctx.ground_populations(&x_a));
            if loss.energy > loss.escape {
                // Lost at the jump. The readings and windows before it take the path every step takes (FINAL §2.5, one
                // path; `Path::at`): the reference flow from the step's start plus a constant extra force `drive`. Its
                // parts, as apportioned here (s* = s_a, the time from the step's start to the losing jump):
                // - the kernel's kicks to s* (`kick_sum`) and every jump's recoil and absorbed momentum in the step,
                //   the losing jump's included (`jump_kick`): their sum over s*, so the path reaches the momentum the
                //   atom has just after the losing jump at s*, as a finished step's path reaches its end's change at τ;
                // - the reference's force and the diffusion's drift: rates, as in a finished step;
                // - the diffusion's push: the whole step's ΔW, ΔZ over the whole τ (and `Path::tau` the whole τ),
                //   because the Brownian path is drawn on [t0, t0 + τ] whatever happens in it: a reading at t < t0 + s*
                //   takes the linear share σΔW, σ = (t − t0)/τ, plus the bridge at σ conditioned on ΔW and ΔZ
                //   (`Run::read`), which together are that Brownian path's value at t; dividing by s* would break the
                //   bridge's σ. The factor Λ is the middle state's, or the post-jump state's where the jump came first.
                // Justification and its cost: a finished step spreads every jump's recoil linearly over τ too, so a
                // reading inside a step sees σ of a jump that may come after it. Over trajectories the jump time is
                // uniform in the step, so the mean momentum is right to first order in Γτ (Γ the jump rate) and ⟨κ²⟩
                // is low by σ(1 − σ)·Γτ·⟨|Δκ_jump|²⟩ per reading: a step error, vanishing with τ, that the τ/2τ
                // difference reads. Here the losing jump always sits at the end of the span, so a reading at
                // t < t0 + s* takes the share (t − t0)/s* of a recoil that has not happened -- a recoil conditioned on
                // taking the atom past escape.
                // That bias is the price of the one path; it touches only the κ (T, velocity, push) of the readings
                // and windows between the step's start and the loss, of a trajectory lost in that step (a share
                // ~ loss rate × τ of the held atoms at that reading), never the rows (they read the internal state),
                // and it vanishes with τ like every in-step error, read by the same difference.
                let t = t0 + s_a;
                let (rate, drift, scale) = diffusion(&ctx.channels, mid.jumps(), &at_middle, model.classes(), x_mid.as_ref().unwrap_or(&x_a), ctx.state_channels.as_ref().zip(mid.split_s()).map(|(c, s)| (c, s.0, s.1)));
                let (lambda, _) = factor(&rate, scale, 4 * n + 13);
                let (dw, dz, _) = brownian.increment(t0, t0 + tau);
                let (push, _) = spreading(&reference, hm, tau, &through(&lambda, &dw), &through(&lambda, &dz));
                let drive: Vec3 = std::array::from_fn(|a| (kick_sum[a] + jump_kick[a]) / s_a + reference_gradient[a] + drift[a] + push[a] / tau);
                let path = Path { reference, t0, tau, r0: state.r, kappa0: state.kappa, drive, factor: lambda, increment: dw, moment: dz, hbar_over_mass: hm };
                *state = State { t, r: rh, kappa: at_jump, psi: to_psi(&x_a, u), jumps: state.jumps, log_norm: 0.0 };
                work += 6.0 * ELEMENTARY + 60.0;
                let StepIn { gk, grads, .. } = whole_in;
                let (gk, grads) = (retyped(gk), retyped(grads));
                PRELUDE.with(|p| *p.borrow_mut() = Prelude { beats, at_middle, used, doppler: state_doppler, nu, x0: x_start, active, g0, gk, grads, occupied, inside });
                return Ok(Stepped { deviation: deviation(&mid, tau, kernel_err), unresolved: false, lost: Some(t), readings, photons, lines, walked, path: Some(path), work: Work(work) });
            }
            tp = parts::mark(Part::Jump, tp);
            if s_a >= tau * (1.0 - JUMP_TIME) {
                x_mid.get_or_insert_with(|| x_a.clone());
                break;
            }
            if x_mid.is_none() && s_a >= half {
                x_mid = Some(x_a.clone());
            }
        }
        if next_stop < stops.len() {
            let (rows, lifted, _) = ctx.rows(&mid, &x_a);
            for &t in &stops[next_stop..] {
                readings.push(Bystander { t, rows: rows.clone(), lifted, photons: lines });
            }
        }
        tp = parts::mark(Part::Readings, tp);
        let dk: Vec3 = std::array::from_fn(|i| kick_sum[i] + tau * reference_gradient[i]);
        let x_m = x_mid.expect("the middle is passed");
        let (rate, drift, scale) = diffusion(&ctx.channels, mid.jumps(), &at_middle, model.classes(), &x_m, ctx.state_channels.as_ref().zip(mid.split_s()).map(|(c, s)| (c, s.0, s.1)));
        tp = parts::mark(Part::DiffusionPass, tp);
        let (lambda, _) = factor(&rate, scale, 4 * n + 13);
        tp = parts::mark(Part::Factor, tp);
        let (dw, dz, _) = brownian.increment(t0, t0 + tau);
        tp = parts::mark(Part::Brownian, tp);
        let (push, shift) = spreading(&reference, hm, tau, &through(&lambda, &dw), &through(&lambda, &dz));
        let change: Vec3 = std::array::from_fn(|a| dk[a] + jump_kick[a] + tau * drift[a] + push[a]);
        let k_mid: Vec3 = std::array::from_fn(|a| kh[a] + change[a]);
        let r_mid: Vec3 = std::array::from_fn(|a| rh[a] - hm * shift[a]);
        let (r1, k1, _) = reference.flow(&r_mid, &k_mid, half, hm);
        let psi = to_psi(&x_a, 0.5);
        let norm: f64 = psi.iter().map(|c| c.norm_sqr()).sum();
        if !(norm > 0.0 && norm.is_finite()) || !r1.iter().chain(&k1).all(|x| x.is_finite()) {
            return Err(refuse("这一步的末态不是数".into()));
        }
        let sc = 1.0 / norm.sqrt();
        let path = Path { reference, t0, tau, r0: state.r, kappa0: state.kappa, drive: change.map(|c| c / tau), factor: lambda, increment: dw, moment: dz, hbar_over_mass: hm };
        *state = State { t: t0 + tau, r: r1, kappa: k1, psi: psi.iter().map(|c| c.scale(sc)).collect(), jumps: state.jumps, log_norm: law_a };
        work += 6.0 * COMPLEX * elements as f64 + 6.0 * ELEMENTARY + 60.0 + n as f64 * (ELEMENTARY + 2.0 * COMPLEX);
        let StepIn { gk, grads, .. } = whole_in;
        let (gk, grads) = (retyped(gk), retyped(grads));
        PRELUDE.with(|p| *p.borrow_mut() = Prelude { beats, at_middle, used, doppler: state_doppler, nu, x0: x_start, active, g0, gk, grads, occupied, inside });
        let out = Ok(Stepped { deviation: deviation(&mid, tau, kernel_err), unresolved: false, lost: None, readings, photons, lines, walked, path: Some(path), work: Work(work) });
        parts::mark(Part::StepEnd, tp);
        out
    }
}

/// The step's node deviation times τ and the kernel's own error over its pieces (`kernel_err`, ∫ of the bound relative
/// to the state, spec §2), added to both: (x_pop, x_T)·τ + ∫ε ds.
fn deviation(node: &Node, tau: f64, kernel_err: f64) -> (f64, f64) {
    let [x_pop, x_t] = node.deviation();
    (0.0_f64.max(x_pop) * tau + kernel_err, 0.0_f64.max(x_t) * tau + kernel_err)
}
