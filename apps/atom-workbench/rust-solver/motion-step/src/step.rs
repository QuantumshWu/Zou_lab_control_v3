//! One step A(τ/2)·B(τ)·A(τ/2) (spec `14_step.md` §1–§8; FINAL_8state_pipeline §2.4; the `step` module of
//! `03_engineering.md` §1, owner of the judgement "一步是否被拒" (`Step::attempt`), `20_ownership.md` §2).
//!
//! The step on G (one node a step): the reference's half flow to (r_h, κ_h) (`reference.rs`); the middle node at
//! (r_h, κ_h, t_m); the path's momentum κ_p = κ_h + Δκ/2 predicted from the force on the start state at the middle node,
//! its velocity v = (ħ/m)κ_p for the Doppler frame; the propagation B on [0, τ] by the known-frequency kernel
//! (`kernel.rs`; its closed form where no coupling slot is active, `closed.rs`) in pieces split at the jumps,
//! with the photons (`photon.rs`) and the loss after each jump; the diffusion on the middle state (`noise.rs`) through
//! the trajectory's Brownian increment (`brownian.rs`); the second half flow. A step depends on its own inputs alone, no
//! state across steps (`01_principles.md` §3.8).

use motion_core::larger;
use motion_core::parts::{self, Part};
use crate::brownian::Brownian;
use crate::domain::{fastest_decay, resolved};
use crate::kernel::{Kernel, StepIn};
use crate::closed::Closed;
use crate::noise::{diffusion, factor, spreading, through};
use crate::pattern::Pattern;
use crate::photon::{channels_at, emit, ChannelLayout};
use crate::reference::Reference;
use motion_atom::{Depths, Quadratic, GROUND};
use motion_core::{Purpose, Stream, Vec3, Work, C64, COMPLEX, ELEMENTARY};
use motion_model::{Making, Model, Node, Walked};

/// The pieces (stretches between jumps) one step may take before it is refused and halved. Basis: a guard against a
/// step that never ends, not an accuracy setting -- pieces ≈ 1 + R·τ for a jump rate R, and a step the pilot's τ/2τ
/// read lets stand has R·τ ≪ 1; a step past 10⁴ jumps is halved (`trajectory::advance`) until it fits, the same
/// trajectory at a shorter step.
const MOST_PIECES: usize = 10_000;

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

/// A bystander's reading inside a step: the time, the shown rows, and the state there in the node's frame (ψ
/// normalized, the jumps and the law at that time).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Bystander {
    pub t: f64,
    pub rows: Vec<f64>,
    /// The bound on each shown row by the lift's tail (`Ctx::rows`).
    pub lifted: f64,
    pub psi: Vec<C64>,
    pub jumps: u64,
    pub log_norm: f64,
}

/// One step of length τ on a model (spec §1–§8).
#[derive(Clone, Debug)]
pub struct Step {
    /// τ (µs).
    pub tau: f64,
    /// The kernel's tolerance b (`kernel::StepIn::tol`), a relative accuracy (dimensionless), booked as b times each
    /// piece's length into the deviation; the trajectory gives `units::KERNEL_TOLERANCE` (FINAL §2.10).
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
    /// Per beat slot its integer vector and its partner, the slot of the opposite beat.
    pub beats: Vec<(Vec<i32>, Option<usize>)>,
    /// The decomposition's blocks (the split's parts when split, else the structure's exact blocks).
    pub blocks: Vec<Vec<usize>>,
    /// The domain's fastest decay (1/µs).
    pub limit: f64,
    /// The channels' layout (`photon::ChannelLayout`), made once a run.
    pub channels: ChannelLayout,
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
        let coordinates: Vec<Vec<i32>> = structure.beats.iter().map(|b| b.coordinates.clone()).collect();
        let beats = coordinates
            .iter()
            .map(|c| {
                let opposite: Vec<i32> = c.iter().map(|x| -x).collect();
                (c.clone(), coordinates.iter().position(|d| *d == opposite))
            })
            .collect();
        let split = model.split();
        let parts: Option<Vec<Vec<usize>>> = split.split.then(|| split.parts.iter().flatten().cloned().collect());
        let blocks = parts.clone().unwrap_or_else(|| structure.blocks.clone());
        let pattern = Pattern::of(&blocks, model.retained().states.len());
        let mut reference = [0.0; GROUND];
        reference[state.min(GROUND - 1)] = 1.0;
        Context {
            model,
            hbar_over_mass: scene.hbar_over_mass(),
            depths: model.depths(),
            reference,
            waves,
            beats,
            blocks,
            limit: fastest_decay(&model.atom().emission, GROUND),
            channels: ChannelLayout::of(model.layout(), model.split()),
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

    /// K·v of an integer frequency vector at the path's momentum (rad/µs): the Doppler shift's linear part.
    fn doppler(&self, coordinates: &[i32], kappa: &Vec3) -> f64 {
        let scene = self.model.scene();
        scene.doppler(coordinates, kappa) - scene.doppler(coordinates, &[0.0; 3])
    }

    /// The shown rows of x (spec 14 §9; 13 §1 `lift`): P's states their own |x_p|², the folded states Q (the fold
    /// plan's `q`, the lift's rows in their order) the lift's |(Lx)_q|², the reading step's middle node's, all normalized to Σ = 1.
    /// Precondition: the node made with `Making { lift: true }` (a reading step's lift node, made apart from the step's
    /// own lean node at the same point, the lift alone: `lift_only`); without a lift Q's rows are
    /// zero. With them the bound the lift's tail ε (`Node::lift_tail`, per element) puts on every shown row: |δ(Lx)_q| ≤
    /// d = ε·Σ_p|x_p|, so the unnormalized Q row moves by δr_q ≤ (2|(Lx)_q| + d)·d, the total by δT = Σ_q δr_q, and a
    /// normalized row s_i by at most (δr_i + s_i·δT)/(T − δT) (P's rows δr = 0); one where δT ≥ T. Zero without the lift.
    /// Work: n_Q·n `COMPLEX` + 4·32, with the lift n + 8·n_Q more.
    pub fn rows(&self, node: &Node, x: &[C64]) -> (Vec<f64>, f64, Work) {
        let retained = &self.model.retained().states;
        let mut rows = vec![0.0; motion_atom::STATES];
        for (p, &s) in retained.iter().enumerate() {
            rows[s] = x[p].norm_sqr();
        }
        let mut work = 4.0 * motion_atom::STATES as f64;
        let mut moved: Vec<(usize, f64)> = Vec::new();
        if let Some((lift, _)) = node.lift() {
            let n = x.len();
            let d = node.lift_tail() * x.iter().map(|c| c.norm_sqr().sqrt()).sum::<f64>();
            // The lift's rows are the fold plan's Q states, in its order (`FoldPlan::q`).
            let folded = &self.model.fold_plan().q;
            for (q, &s) in folded.iter().enumerate().take(lift.len() / n.max(1)) {
                let a = (0..n).fold(C64::ZERO, |acc, p| acc.mul_add(lift[q * n + p], x[p]));
                rows[s] = a.norm_sqr();
                moved.push((s, (2.0 * a.norm_sqr().sqrt() + d) * d));
            }
            work += COMPLEX * lift.len() as f64 + (n + 8 * moved.len()) as f64;
        }
        let total: f64 = rows.iter().sum();
        let shown: Vec<f64> = rows.iter().map(|r| r / total).collect();
        let whole: f64 = moved.iter().map(|m| m.1).sum();
        let lifted = if whole == 0.0 {
            0.0
        } else if whole < total {
            let most_shown = shown.iter().copied().fold(0.0, larger);
            let most_q = moved.iter().map(|&(s, m)| m + shown[s] * whole).fold(0.0, larger);
            (most_q.max(most_shown * whole) / (total - whole)).min(1.0)
        } else {
            1.0
        };
        (shown, lifted, Work(work))
    }
}

/// The ground populations of shown rows, normalized to Σ = 1 (the loss energy's weights).
pub(crate) fn ground_populations(rows: &[f64]) -> [f64; GROUND] {
    let total: f64 = rows[..GROUND].iter().sum();
    std::array::from_fn(|g| if total > 0.0 { rows[g] / total } else { 1.0 / GROUND as f64 })
}

thread_local! {
    /// The step's kernels on this thread: the whole step's and the piece before a jump's (`kernel::Kernel`), and the
    /// closed form for a step without couplings (`closed::Closed`). Their buffers are reused step after step; no
    /// number carries from one step to the next.
    static KERNELS: std::cell::RefCell<(Kernel, Kernel, Closed)> = std::cell::RefCell::new((Kernel::default(), Kernel::default(), Closed::default()));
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
    /// path momentum and its Doppler frame; the propagation on [0, τ] in pieces split at the jumps -- the closed form
    /// where no coupling slot is active (`closed.rs`), else the kernel, the piece before a jump by its own nodes' partial
    /// weights, the piece after it by the walk's own gaps (`Kernel::remainder`) whether the step reads or not; the
    /// photons; the diffusion in one pass over the channels at the middle state; the Brownian increment and the second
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
        // readings are bystanders); every other node of the process is the full one. A reading step makes the lift
        // apart, at the same point: the lift alone (`Making::lift_only`, LIMIT_A §4.3), what the shown rows read.
        let mid = model.node(rh, kh, tm, Making { lean: true, ..Making::default() }).map_err(StepError::Failed)?;
        work += mid.work().0;
        tp = parts::mark(Part::Node, tp);
        let lifted = if stops.is_empty() {
            None
        } else {
            let l = model.node(rh, kh, tm, Making { lift: true, lift_only: true, ..Making::default() }).map_err(StepError::Failed)?;
            work += l.work().0;
            tp = parts::mark(Part::Lift, tp);
            Some(l)
        };
        let shown = lifted.as_ref().unwrap_or(&mid);
        let (n, slots) = (mid.dimension(), mid.beats().len());
        let beats: Vec<f64> = mid.beats().iter().map(|b| b.value).collect();
        let at_middle: Vec<C64> = beats.iter().map(|b| C64::cis(-b * tm)).collect();
        let norm0: f64 = state.psi.iter().map(|c| c.norm_sqr()).sum();
        let reference_gradient = reference.force_at(&rh);
        // The slots with any number at this node (the rest are empty in the model's structure).
        let nonzero = |m: &[C64]| m.iter().any(|z| *z != C64::ZERO);
        let used: Vec<usize> = (0..slots).filter(|&k| k == 0 || nonzero(mid.generator(k)) || nonzero(mid.decay(k)) || (0..3).any(|i| nonzero(mid.gradient(i, k)))).collect();
        let mut predicted = [0.0; 3];
        for (i, p) in predicted.iter_mut().enumerate() {
            let mut f = 0.0;
            for &k in &used {
                f += (at_middle[k] * ctx.pattern.form(mid.gradient(i, k), &state.psi)).re;
            }
            *p = tau * (-f / norm0 + reference_gradient[i]);
        }
        work += 3.0 * used.len() as f64 * COMPLEX * (n * n + n) as f64 + slots as f64 * ELEMENTARY;
        let elements: usize = mid.classes().iter().flat_map(|c| c.components.iter()).map(|c| c.entries.len()).sum();
        let gathered_n = mid.classes().iter().map(|c| c.components.len()).sum::<usize>();
        let jump_work = 4.0 * COMPLEX * elements as f64 + COMPLEX * (n * n) as f64 * gathered_n as f64 * 4.0 + 9.0 * COMPLEX * n as f64 + 2.0 * (3.0 * ELEMENTARY + 30.0) + 12.0 * n as f64 + 2.0 * ELEMENTARY;
        let kp: Vec3 = std::array::from_fn(|a| kh[a] + 0.5 * predicted[a]);
        let v: Vec3 = kp.map(|k| hm * k);
        let state_doppler: Vec<f64> = ctx.waves.iter().map(|k| k[0] * v[0] + k[1] * v[1] + k[2] * v[2]).collect();
        let nu: Vec<f64> = (0..slots).map(|k| beats[k] - ctx.beats.get(k).map_or(0.0, |(c, _)| ctx.doppler(c, &kp))).collect();
        let to_x = |psi: &[C64], s: f64| -> Vec<C64> { psi.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(-d * tau * s)).collect() };
        let to_psi = |x: &[C64], s: f64| -> Vec<C64> { x.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(d * tau * s)).collect() };
        let x0 = to_x(&state.psi, -0.5);
        let phase = |k: usize, u: f64| at_middle[k] * C64::cis(-nu[k] * tau * u);
        let active: Vec<usize> = used.iter().copied().filter(|&k| k > 0 && (nonzero(mid.generator(k)) || (0..3).any(|i| nonzero(mid.gradient(i, k))))).collect();
        let (intensity, _) = model.scene().light().intensity_share(&rh);
        let mut walked = Walked::default();
        walked.note(&mid.kappa, intensity);
        let split = model.split();
        let certificate = split.split.then(|| (model.reach(), split.kappa_split.as_slice()));
        let start_hazard = {
            let norm: f64 = x0.iter().map(|c| c.norm_sqr()).sum();
            let mut h = 0.0;
            for &k in &used {
                h += (phase(k, -0.5) * ctx.pattern.form(mid.decay(k), &x0)).re;
            }
            h / norm
        };
        if !resolved(ctx.limit, certificate, start_hazard, intensity, &kh) {
            return Ok(Stepped { deviation: (0.0, 0.0), unresolved: true, lost: None, readings: Vec::new(), photons: Vec::new(), walked, path: None, work: Work(work) });
        }
        // B: the kernel on [0, τ] in pieces split at the jumps.
        let mut g0 = mid.generator(0).to_vec();
        for (s, d) in state_doppler.iter().enumerate() {
            g0[s * n + s] += C64::real(*d);
        }
        let mut grads: Vec<[&[C64]; 3]> = vec![[mid.gradient(0, 0), mid.gradient(1, 0), mid.gradient(2, 0)]];
        for &k in &active {
            grads.push([mid.gradient(0, k), mid.gradient(1, k), mid.gradient(2, k)]);
        }
        let mut stream = Stream::new(ctx.seed, Purpose::Jump(state.jumps), ctx.trajectory);
        let mut log_threshold = stream.uniform().ln();
        let (mut s_a, mut x_a, mut law_a) = (0.0f64, x0, state.log_norm);
        let (mut kick_sum, mut jump_kick, mut photons) = ([0.0f64; 3], [0.0f64; 3], Vec::new());
        let mut x_mid: Option<Vec<C64>> = None;
        let mut readings = Vec::new();
        let fraction = |t: f64| (t - tm) / tau;
        let mut next_stop = 0usize;
        let mut buf: Vec<C64> = Vec::with_capacity(n);
        let mut pieces = 0usize;
        tp = parts::mark(Part::SetUp, tp);
        loop {
            pieces += 1;
            if pieces > MOST_PIECES {
                return Err(refuse("内核的这一步走不到头（超过一万段）".into()));
            }
            let len = tau - s_a;
            let u0 = s_a / tau - 0.5;
            let gk: Vec<(&[C64], f64, C64)> = active.iter().map(|&k| (mid.generator(k), nu[k], phase(k, u0))).collect();
            let x_seg = x_a.clone();
            let inp = StepIn { n, blocks: &ctx.blocks, g0: &g0, gk, grads: grads.clone(), tau: len, x0: &x_seg, tol };
            // Whether the whole piece's kernel still holds its own node store after a jump (the remainder reads it).
            let mut intact = false;
            parts::mark(Part::SetUp, tp);
            let outcome = KERNELS.with(|kk| {
                let mut q = parts::now();
                let mut kk = kk.borrow_mut();
                let (whole, part, closed) = &mut *kk;
                // the centres' phase back: x (the step's frame) = x̃·e^{−ics}
                let back = |centre: &[f64], x: &mut Vec<C64>, s: f64| {
                    for (p, c) in x.iter_mut().enumerate() {
                        *c = *c * C64::cis(-centre[p] * s);
                    }
                };
                if inp.gk.is_empty() {
                    // No coupling in the step: the kernel's closed-form limit.
                    parts::count(Part::ClosedBranch);
                    if s_a == 0.0 {
                        whole.reuse = false;
                        whole.decomp_only = true;
                        whole.run(&inp);
                        whole.decomp_only = false;
                        q = parts::mark(Part::Decomposition, q);
                        closed.prepare(whole, &inp);
                        q = parts::mark(Part::ClosedPrepare, q);
                    }
                    closed.start(&x_seg);
                    q = parts::mark(Part::ClosedStart, q);
                    let target = log_threshold - law_a;
                    let jump = closed.jump(target, len, JUMP_TIME * tau);
                    q = parts::mark(Part::JumpSearch, q);
                    let end = jump.unwrap_or(len);
                    let kick = closed.kick_on(0.0, end, 0.0);
                    q = parts::mark(Part::Kick, q);
                    kernel_err += closed.est.max(tol) * end;
                    work += if s_a == 0.0 { 8.0 * (n * n * n) as f64 * COMPLEX } else { 0.0 } + 3.0 * (closed.m * n * n) as f64 * COMPLEX;
                    let centre = whole.centre[..n].to_vec();
                    let mut reads: Vec<(usize, f64, Vec<C64>, f64)> = Vec::new();
                    while next_stop < stops.len() {
                        let u = fraction(stops[next_stop]);
                        let s = ((u + 0.5) * tau - s_a).max(0.0);
                        if s > end {
                            break;
                        }
                        let ln = closed.x_at(s, &mut buf);
                        let mut x = buf.clone();
                        back(&centre, &mut x, s);
                        reads.push((next_stop, u, x, ln));
                        next_stop += 1;
                    }
                    let mut xm = None;
                    if x_mid.is_none() && half - s_a <= end {
                        let s = half - s_a;
                        closed.x_at(s, &mut buf);
                        let mut x = buf.clone();
                        back(&centre, &mut x, s);
                        xm = Some(x);
                    }
                    let law = closed.x_at(end, &mut buf);
                    let mut x = buf.clone();
                    back(&centre, &mut x, end);
                    parts::mark(Part::StatesAt, q);
                    return (jump, kick, law, x, reads, xm);
                }
                parts::count(Part::CoupledBranch);
                whole.reuse = s_a > 0.0;
                whole.run(&inp);
                q = parts::mark(Part::CoupledKernel, q);
                let target = log_threshold - law_a;
                let jump = whole.jump_time(&inp, target, JUMP_TIME * tau);
                q = parts::mark(Part::JumpSearch, q);
                let centre = whole.centre[..n].to_vec();
                let end = jump.unwrap_or(len);
                kernel_err += whole.booked.max(tol) * end;
                kernel_err += whole.walk_err * end;
                work += if s_a == 0.0 { 8.0 * (n * n * n) as f64 * COMPLEX } else { 0.0 } + (whole.points.max(1) * (inp.gk.len() + 4) * n * n) as f64 * COMPLEX;
                // the readings and the middle inside [s_a, s_a + end]
                let mut reads: Vec<(usize, f64, Vec<C64>, f64)> = Vec::new();
                while next_stop < stops.len() {
                    let u = fraction(stops[next_stop]);
                    let s = ((u + 0.5) * tau - s_a).max(0.0);
                    if s > end {
                        break;
                    }
                    let ln = whole.x_at(&inp, s, &mut buf);
                    let mut x = buf.clone();
                    back(&centre, &mut x, s);
                    reads.push((next_stop, u, x, ln));
                    next_stop += 1;
                }
                let mut xm = None;
                if x_mid.is_none() && half - s_a <= end {
                    let s = half - s_a;
                    whole.x_at(&inp, s, &mut buf);
                    let mut x = buf.clone();
                    back(&centre, &mut x, s);
                    xm = Some(x);
                }
                let q = parts::mark(Part::StatesAt, q);
                let res = match jump {
                    None => {
                        let mut x = whole.x_end.clone();
                        back(&centre, &mut x, len);
                        (None, whole.kick, whole.law, x, reads, xm)
                    }
                    Some(sj) => {
                        // the sums before the jump: the step's own nodes' partial weights where they hold, else the
                        // kernel again on [0, s*] on the same decomposition
                        let inp2 = StepIn { tau: sj, gk: inp.gk.clone(), grads: inp.grads.clone(), ..inp };
                        let partial = whole.prefix_sums(&inp, sj);
                        intact = partial;
                        if partial {
                            let ln = whole.x_at(&inp, sj, &mut buf);
                            part.kick = whole.kick;
                            part.law = ln;
                            part.x_end.clone_from(&buf);
                        } else {
                            whole.reuse = true;
                            whole.run(&inp2);
                            work += (whole.points.max(1) * (inp2.gk.len() + 4) * n * n) as f64 * COMPLEX;
                            part.kick = whole.kick;
                            part.law = whole.law;
                            part.x_end.clone_from(&whole.x_end);
                        }
                        let mut x = part.x_end.clone();
                        back(&centre, &mut x, sj);
                        (Some(sj), part.kick, part.law, x, reads, xm)
                    }
                };
                parts::mark(Part::CoupledRest, q);
                res
            });
            tp = parts::now();
            let (jump, k_part, law_part, x_end, reads, xm) = outcome;
            if xm.is_some() {
                x_mid = xm;
            }
            for (_, u, x, ln) in reads {
                let (rows, lifted, _) = ctx.rows(shown, &x);
                let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
                let psi: Vec<C64> = to_psi(&x, u).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
                readings.push(Bystander { t: stops[readings.len()], rows, lifted, psi, jumps: state.jumps, log_norm: law_a + ln });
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
            let (channels, _) = channels_at(&ctx.channels, &[&mid], &[1.0], &ph);
            let (photon, _) = emit(&channels, model.classes(), model.atom().lab_map(), &x_end, &mut stream).map_err(StepError::Failed)?;
            for a in 0..3 {
                jump_kick[a] += photon.recoil[a] + photon.absorbed[a];
            }
            photons.push(photon.wave_number);
            work += jump_work;
            state.jumps += 1;
            stream = Stream::new(ctx.seed, Purpose::Jump(state.jumps), ctx.trajectory);
            log_threshold = stream.uniform().ln();
            x_a = photon.state;
            law_a = 0.0;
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
                let channels = channels_at(&ctx.channels, &[&mid], &[1.0], &at_middle).0;
                let (rate, drift, scale) = diffusion(&channels, model.classes(), x_mid.as_ref().unwrap_or(&x_a));
                let (lambda, _) = factor(&rate, scale, 4 * n + 13);
                let (dw, dz, _) = brownian.increment(t0, t0 + tau);
                let (push, _) = spreading(&reference, hm, tau, &through(&lambda, &dw), &through(&lambda, &dz));
                let drive: Vec3 = std::array::from_fn(|a| (kick_sum[a] + jump_kick[a]) / s_a + reference_gradient[a] + drift[a] + push[a] / tau);
                let path = Path { reference, t0, tau, r0: state.r, kappa0: state.kappa, drive, factor: lambda, increment: dw, moment: dz, hbar_over_mass: hm };
                *state = State { t, r: rh, kappa: at_jump, psi: to_psi(&x_a, u), jumps: state.jumps, log_norm: 0.0 };
                work += 6.0 * ELEMENTARY + 60.0;
                return Ok(Stepped { deviation: deviation(&mid, tau, kernel_err), unresolved: false, lost: Some(t), readings, photons, walked, path: Some(path), work: Work(work) });
            }
            tp = parts::mark(Part::Jump, tp);
            if s_a >= tau * (1.0 - JUMP_TIME) {
                x_mid.get_or_insert_with(|| x_a.clone());
                break;
            }
            if x_mid.is_none() && s_a >= half {
                x_mid = Some(x_a.clone());
            }
            // the piece after the jump from the walk's own gaps (`Kernel::remainder`), no second kernel -- whether the
            // step reads or not (the readings are bystanders: the readings after the jump are taken apart, below)
            if intact {
                let half_rel = half - (s_a - sj);
                let after_jump = x_a.clone();
                let done = KERNELS.with(|kk| {
                    let whole = &mut kk.borrow_mut().0;
                    let xk: Vec<C64> = x_a.iter().enumerate().map(|(p, c)| *c * C64::cis(whole.centre[p] * sj)).collect();
                    whole.remainder(&inp, sj, &xk)?;
                    if whole.law <= log_threshold {
                        return None;
                    }
                    let xe: Vec<C64> = whole.x_end.iter().enumerate().map(|(p, c)| *c * C64::cis(-whole.centre[p] * len)).collect();
                    let xm: Option<Vec<C64>> = (half_rel > sj).then(|| whole.x_mid.iter().enumerate().map(|(p, c)| *c * C64::cis(-whole.centre[p] * half_rel)).collect());
                    Some((whole.kick, whole.law, xe, xm, whole.rem_err))
                });
                if let Some((kr, lr, xe, xm, rem_err)) = done {
                    // The readings after the jump (no further jump in the step): the kernel on the rest of the step from
                    // the state after the jump, on the step's other kernel, read alone -- nothing of it enters the step.
                    if next_stop < stops.len() {
                        let u0 = s_a / tau - 0.5;
                        let gk: Vec<(&[C64], f64, C64)> = active.iter().map(|&k| (mid.generator(k), nu[k], phase(k, u0))).collect();
                        let inp = StepIn { n, blocks: &ctx.blocks, g0: &g0, gk, grads: grads.clone(), tau: tau - s_a, x0: &after_jump, tol };
                        let reads: Vec<(f64, Vec<C64>, f64)> = KERNELS.with(|kk| {
                            let part = &mut kk.borrow_mut().1;
                            part.reuse = false;
                            part.run(&inp);
                            let centre = part.centre[..n].to_vec();
                            stops[next_stop..]
                                .iter()
                                .map(|&t| {
                                    let u = fraction(t);
                                    let s = ((u + 0.5) * tau - s_a).max(0.0);
                                    let ln = part.x_at(&inp, s, &mut buf);
                                    let x: Vec<C64> = buf.iter().enumerate().map(|(p, c)| *c * C64::cis(-centre[p] * s)).collect();
                                    (u, x, ln)
                                })
                                .collect()
                        });
                        for (u, x, ln) in reads {
                            let (rows, lifted, _) = ctx.rows(shown, &x);
                            let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
                            let psi: Vec<C64> = to_psi(&x, u).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
                            readings.push(Bystander { t: stops[readings.len()], rows, lifted, psi, jumps: state.jumps, log_norm: ln });
                        }
                        next_stop = stops.len();
                    }
                    // the remainder's walk rests over [s*, len], and its sums at the kernel's tolerance as every piece's
                    kernel_err += (rem_err + tol) * (len - sj);
                    for a in 0..3 {
                        kick_sum[a] += kr[a];
                    }
                    law_a = lr;
                    x_a = xe;
                    if x_mid.is_none() {
                        if let Some(xm) = xm {
                            x_mid = Some(xm);
                        }
                    }
                    tp = parts::mark(Part::Remainder, tp);
                    break;
                }
                tp = parts::mark(Part::Remainder, tp);
            }
        }
        if next_stop < stops.len() {
            let (rows, lifted, _) = ctx.rows(shown, &x_a);
            let norm: f64 = x_a.iter().map(|c| c.norm_sqr()).sum();
            let psi: Vec<C64> = to_psi(&x_a, 0.5).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
            for &t in &stops[next_stop..] {
                readings.push(Bystander { t, rows: rows.clone(), lifted, psi: psi.clone(), jumps: state.jumps, log_norm: law_a });
            }
        }
        tp = parts::mark(Part::Readings, tp);
        let dk: Vec3 = std::array::from_fn(|i| kick_sum[i] + tau * reference_gradient[i]);
        let x_m = x_mid.expect("the middle is passed");
        let channels = channels_at(&ctx.channels, &[&mid], &[1.0], &at_middle).0;
        tp = parts::mark(Part::Channels, tp);
        let (rate, drift, scale) = diffusion(&channels, model.classes(), &x_m);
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
        let out = Ok(Stepped { deviation: deviation(&mid, tau, kernel_err), unresolved: false, lost: None, readings, photons, walked, path: Some(path), work: Work(work) });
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
