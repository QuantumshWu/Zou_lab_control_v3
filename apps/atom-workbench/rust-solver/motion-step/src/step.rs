//! One step A(τ/2)·B(τ)·A(τ/2) (spec `14_step.md` §1–§8; the `step` module of `03_engineering.md` §1, owner of the
//! judgement "一步是否被拒" (`Step::attempt`), `20_ownership.md` §2).
//!
//! The step: the reference's half flow to (r_h, κ_h) (`reference.rs`); the middle node at (r_h, κ_h, t_m); the path's
//! momentum κ_p = κ_h + Δκ/2 predicted from the force on the start state at the middle node, its velocity
//! v = (ħ/m)κ_p for the Doppler frame and the end nodes' places r_h ± vτ/2 (explicit models); the propagation B with
//! its quadrature, jumps and photons (`picture.rs`, `quadrature.rs`, `jump.rs`, `photon.rs`); the kick (`kick.rs`) and
//! the diffusion (`noise.rs`, `brownian.rs`) at r_h; the second half flow. The nodes are made at κ_h (κ enters the fold
//! only through its denominators); the path's own Doppler is the frame's (`picture.rs`). A step depends on its own
//! inputs alone, no state across steps (`01_principles.md` §3.8).

use crate::brownian::Brownian;
use crate::cut;
use crate::domain::{fastest_decay, resolved};
use crate::jump::find;
use crate::kick::{kick, Pattern, Sums};
use crate::noise::{diffusion, factor, fast_noise_on_step, spreading, through, total_force};
use crate::photon::{channels_at, emit, ChannelLayout};
use crate::picture::{Picture, Term};
use crate::quadrature::lay;
use crate::reference::Reference;
use motion_atom::{Depths, Quadratic, GROUND};
use motion_core::{Herm, Mat, Purpose, Stream, Vec3, Work, C64, COMPLEX, ELEMENTARY};
use motion_model::{Making, Model, Node, NodeRef, Walked};

/// The scheme's own refusal of a step (spec §9): the step is halved; refused down to the time's round-off, the
/// trajectory fails.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused {
    /// The step's start (µs).
    pub t: f64,
    /// Why, in English for the run record.
    pub reason: String,
}

/// Why a step gave no result: refused by the scheme (halve it), or the model gave no number (the trajectory fails,
/// `18_solve.md` §5).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StepError {
    /// Refused, with the work the attempt spent before the refusal.
    Refused(Refused, Work),
    /// Past the caller's budget of counted work (`probe_step`), with the work spent to there.
    OverBudget(Work),
    Failed(String),
}

/// A trajectory's state (r, κ, ψ) at t (spec intro of `14_step.md`): between steps, or at a time inside a step as
/// `Trajectory::state_at` gives it.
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
    /// The cut as the last stretch weighed it (`cut::Weighed`), none where it is to be weighed anew: at the start and
    /// after a jump. Reader: the next step's `cut::choose`; checkpoints carry it, so a replay weighs as the run did.
    pub cut: Option<cut::Weighed>,
    /// LIMIT_S research (`noise::pending_on`; default off, and then zero): the explicit model's fast part's covariance
    /// not yet drawn (1/µm², negative semidefinite), carried across steps and jumps (LIMIT_N2 §5).
    pub pending: motion_core::Mat3,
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
    /// The fast part's account times τ (µs): the map's error and the white-noise approximation's (ν/κ_F,min)².
    pub fast_account: (f64, f64),
    /// The step's nodes noted (`Walked::note`: each node's κ and tweezer intensity share s; `13_node.md` §2.3).
    pub walked: Walked,
    /// The hazard λ (1/µs) of the start state at the middle node, and one jump's counted work there (`probe_step`'s
    /// jump power λ·w).
    pub hazard: f64,
    pub jump_work: f64,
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
    pub explicit: bool,
    pub seed: u64,
    pub trajectory: u64,
    /// The counted work an attempt may spend (`probe_step`'s budget less what the stretch spent; +∞ for a run): past it
    /// the attempt stops at once, `StepError::OverBudget`.
    pub budget: f64,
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
            explicit: model.is_explicit(),
            seed,
            trajectory,
            budget: f64::INFINITY,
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
    /// Precondition: the node made with `Making { lift: true }` (a reading step's middle); without a lift Q's rows are
    /// zero. With them the bound the lift's tail ε (`Node::lift_tail`, per element) puts on every shown row: |δ(Lx)_q| ≤
    /// d = ε·Σ_p|x_p|, so the unnormalized Q row moves by δr_q ≤ (2|(Lx)_q| + d)·d, the total by δT = Σ_q δr_q, and a
    /// normalized row s_i by at most (δr_i + s_i·δT)/(T − δT) (P's rows δr = 0); one where δT ≥ T. Zero without the lift.
    /// Work: n_Q·n `COMPLEX` + 4·32, with the lift n + 8·n_Q more.
    pub fn rows(&self, node: &Node, x: &[C64]) -> (Vec<f64>, f64, Work) {
        let retained = &self.model.retained().states;
        let mut rows = vec![0.0; motion_atom::STATES];
        // CHECK8 research (default off): the ground rows on (1 − ½A)x (order 4).
        let shown_x = if crate::check8::on() && !self.explicit { crate::check8::shown(x) } else { x.to_vec() };
        for (p, &s) in retained.iter().enumerate() {
            rows[s] = shown_x[p].norm_sqr();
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
            let most_shown = shown.iter().copied().fold(0.0, f64::max);
            let most_q = moved.iter().map(|&(s, m)| m + shown[s] * whole).fold(0.0, f64::max);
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

/// The three nodes' Lagrange polynomials at −½, 0, ½ (one node: 1).
fn lagrange(explicit: bool, s: f64) -> [f64; 3] {
    if explicit {
        [2.0 * s * s - s, 1.0 - 4.0 * s * s, 2.0 * s * s + s]
    } else {
        [1.0, 0.0, 0.0]
    }
}

/// ⟨a|M|b⟩ of a row-major n × n slice.
fn bilinear(m: &[C64], a: &[C64], b: &[C64]) -> C64 {
    let n = a.len();
    let mut s = C64::ZERO;
    for p in 0..n {
        let mut row = C64::ZERO;
        for q in 0..n {
            row = row.mul_add(m[p * n + q], b[q]);
        }
        s = s.mul_add(a[p].conj(), row);
    }
    s
}

/// A matrix from a row-major n × n slice.
fn matrix(n: usize, data: &[C64]) -> Mat {
    Mat { rows: n, cols: n, data: data.to_vec() }
}

impl Step {
    /// One step from `state` (spec §1–§8; judgement "一步是否被拒"). Precondition: `brownian` the trajectory's paths;
    /// `stops` the reading times in (t, t + τ]. Guarantee: second order; self-reversible in its conservative part; the
    /// readings bystanders that change nothing; `Refused` by the scheme's own conditions alone (the reference's fixed
    /// point, the decomposition, a state that is no number); `Failed` where the model gives no number. On success the
    /// state is the step's end, or the lost jump's moment, or unchanged when unresolved. Work: the parts' counted work.
    pub(crate) fn attempt(&self, ctx: &Context, state: &mut State, brownian: &mut Brownian, stops: &[f64]) -> Result<Stepped, StepError> {
        // LIMIT_S research switch (`ZLC_MSTEP`, default off): a trajectory's step on a G model by the prototype kernel
        // (`limit_f_step.rs`); a probe's (finite budget) and an explicit model's stay this step's.
        mstep_init();
        if KERNEL_STEP.load(std::sync::atomic::Ordering::Relaxed) && (!ctx.explicit || KERNEL_EXPLICIT.load(std::sync::atomic::Ordering::Relaxed)) && ctx.budget.is_infinite() && !KERNEL_STEP_OFF.with(|c| c.get()) && (!MSTEP_TABLED.load(std::sync::atomic::Ordering::Relaxed) || ctx.model.tables().is_some()) && MSTEP_GATE.load(std::sync::atomic::Ordering::Relaxed) && !crate::check8::plain() {
            return self.attempt_mstep(ctx, state, brownian, stops);
        }
        let _pstep = crate::prof::section(crate::prof::Id::Step);
        let _kt = motion_core::kt::enter(motion_core::kt::STEP_ATTEMPT);
        let (tau, model, hm) = (self.tau, ctx.model, ctx.hbar_over_mass);
        let (half, t0) = (0.5 * tau, state.t);
        let tm = t0 + half;
        let refuse = |reason: String, spent: f64| StepError::Refused(Refused { t: t0, reason }, Work(spent));
        // The caller's budget (`probe_step`): past it the attempt stops at once; the law's own panels flag it.
        let budget = ctx.budget;
        let over = std::cell::Cell::new(false);
        let past = |spent: f64| StepError::OverBudget(Work(spent));
        let (r_start, kappa_start) = (state.r, state.kappa);
        let mut work = 0.0;
        // A: the reference and the half flow.
        let _pr = crate::prof::section(crate::prof::Id::Reference);
        let (reference, (rh, kh), w) = Reference::at(&|p| ctx.potential(p), &state.r, &state.kappa, half, hm).map_err(|(e, spent)| refuse(e, spent.0))?;
        work += w.0;
        drop(_pr);
        // The middle node: with the lift on a reading step; with the probes only on an explicit model (K_f's force
        // operators); the second moment is read on the state (`Node::gradient_moment`) [prototype int:selected.rs
        // l.3894–3907].
        #[allow(unused_mut)]
        let mut mid = node_at(model, &rh, &kh, tm, Making { lift: !stops.is_empty(), probes: if ctx.explicit { motion_model::Probing::FORCE } else { motion_model::Probing::NONE } }).map_err(StepError::Failed)?;
        // CHECK8 research (default off): the reading's deterministic carry on G's own step.
        if crate::check8::reading_on() && !ctx.explicit {
            if let Err(e) = crate::check8::reading(&mid, model, ctx.trajectory, t0, tau, &state.psi, stops) {
                crate::check8::READ_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if crate::check8::READ_FAILS.load(std::sync::atomic::Ordering::Relaxed) < 5 {
                    eprintln!("CHECK8 reading failed: {e}");
                }
            }
        }
        // CHECK8 research (default off): the sparse frozen-point estimate on G's own step (a bystander).
        if crate::check8::sparse_on() && !ctx.explicit {
            crate::check8::sparse_hook(&mid, model, ctx.trajectory, t0, tau, stops);
        }
        // CHECK8 research (default off): the order pair's dense rest slot on a G model's middle node.
        if crate::check8::on() && !crate::check8::reading_on() {
            if ctx.explicit {
                crate::check8::clear();
            } else {
                crate::check8::rewrite(&mut mid).map_err(StepError::Failed)?;
            }
        }
        work += mid.work().0;
        let (n, slots) = (mid.dimension(), mid.beats().len());
        let beats: Vec<f64> = mid.beats().iter().map(|b| b.value).collect();
        let at_middle: Vec<C64> = beats.iter().map(|b| C64::cis(-b * tm)).collect();
        work += slots as f64 * ELEMENTARY;
        // The path's momentum from the force on the start state at the middle node.
        let norm0: f64 = state.psi.iter().map(|c| c.norm_sqr()).sum();
        let reference_gradient = reference.force_at(&rh);
        let mut predicted = [0.0; 3];
        for (i, p) in predicted.iter_mut().enumerate() {
            let mut f = 0.0;
            for k in 0..slots {
                f += (at_middle[k] * ctx.pattern.form(mid.gradient(i, k), &state.psi)).re;
            }
            *p = tau * (-f / norm0 + reference_gradient[i]);
        }
        work += 3.0 * slots as f64 * COMPLEX * (n * n + n) as f64;
        let kp: Vec3 = std::array::from_fn(|a| kh[a] + 0.5 * predicted[a]);
        let v: Vec3 = kp.map(|k| hm * k);
        // The Doppler frame: K_s·v per state, K_k·v per slot.
        let state_doppler: Vec<f64> = ctx.waves.iter().map(|k| k[0] * v[0] + k[1] * v[1] + k[2] * v[2]).collect();
        let nu: Vec<f64> = (0..slots).map(|k| beats[k] - ctx.beats.get(k).map_or(0.0, |(c, _)| ctx.doppler(c, &kp))).collect();
        work += 10.0 * (n + slots) as f64;
        let to_x = |psi: &[C64], s: f64| -> Vec<C64> { psi.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(-d * tau * s)).collect() };
        let to_psi = |x: &[C64], s: f64| -> Vec<C64> { x.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(d * tau * s)).collect() };
        let x0 = to_x(&state.psi, -0.5);
        work += n as f64 * (ELEMENTARY + COMPLEX);
        // The nodes: the middle, and the ends on explicit models.
        let ends = if ctx.explicit {
            let minus = node_at(model, &std::array::from_fn(|a| rh[a] - v[a] * half), &kh, t0, Making { lift: false, probes: motion_model::Probing::FORCE }).map_err(StepError::Failed)?;
            let plus = node_at(model, &std::array::from_fn(|a| rh[a] + v[a] * half), &kh, t0 + tau, Making { lift: false, probes: motion_model::Probing::FORCE }).map_err(StepError::Failed)?;
            work += minus.work().0 + plus.work().0;
            Some((minus, plus))
        } else {
            None
        };
        let nodes: Vec<&Node> = match &ends {
            Some((minus, plus)) => vec![minus, &mid, plus],
            None => vec![&mid],
        };
        // LIMIT_S part 4: the nodes' quadratic along the path, booked (`LIMS_INTERPB`; relative error × τ, as the dense
        // output's quintic)
        let interp_booked = if INTERP_BOOK.load(std::sync::atomic::Ordering::Relaxed) { interp_bound(&nodes, slots, &v, tau) * tau } else { 0.0 };
        if interp_booked > 0.0 {
            work += (24 * slots * n * n) as f64;
        }
        // The Lagrange values (nodes' count of them) and the slots' phases at s, on the stack and into a reused
        // scratch: no allocation a point.
        let lag = |s: f64| lagrange(ctx.explicit, s);
        let phase = |k: usize, s: f64| at_middle[k] * C64::cis(-nu[k] * tau * s);
        let phases_into = |buf: &mut Vec<C64>, s: f64| {
            buf.clear();
            buf.extend((0..slots).map(|k| phase(k, s)));
        };
        let mut scratch: Vec<C64> = Vec::with_capacity(slots);
        // The domain, on the start state at the middle.
        let hazard = |x: &[C64], s: f64| -> f64 {
            let _ph = crate::prof::section(crate::prof::Id::Hazard);
            let l = lag(s);
            let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
            let mut h = 0.0;
            for (node, lj) in nodes.iter().zip(&l) {
                for k in 0..slots {
                    h += lj * (phase(k, s) * ctx.pattern.form(node.decay(k), x)).re;
                }
            }
            h / norm
        };
        let hazard_work = (nodes.len() * slots) as f64 * COMPLEX * (n * n + n) as f64 + 2.0 * slots as f64 * ELEMENTARY;
        let (intensity, w) = model.scene().light().intensity_share(&rh);
        work += w.0 + hazard_work;
        // The step's nodes noted for the walked range (the run's `Outcome::walked`): each its κ and its s.
        let mut walked = Walked::default();
        if let Some((minus, _)) = &ends {
            let (s, w) = model.scene().light().intensity_share(&minus.r);
            work += w.0 + 7.0;
            walked.note(&minus.kappa, s);
        }
        walked.note(&mid.kappa, intensity);
        if let Some((_, plus)) = &ends {
            let (s, w) = model.scene().light().intensity_share(&plus.r);
            work += w.0 + 7.0;
            walked.note(&plus.kappa, s);
        }
        work += 7.0;
        let split = model.split();
        let certificate = split.split.then(|| (model.reach(), split.kappa_split.as_slice()));
        let start_hazard = hazard(&x0, 0.0);
        // One jump's counted work on this step's nodes: the channels at the jump and the photon (`photon.rs`'s counts).
        // The components' elements (sparse, `component`), gathered into the channels at the jump, and the channels' products.
        let elements: usize = mid.classes().iter().flat_map(|c| c.components.iter()).map(|c| c.entries.len()).sum();
        let gathered = mid.classes().iter().map(|c| c.components.len()).sum::<usize>();
        let n2 = (n * n) as f64;
        let jump_work = 4.0 * COMPLEX * (elements * nodes.len()) as f64
            + COMPLEX * n2 * gathered as f64 * 4.0
            + 9.0 * COMPLEX * n as f64
            + 2.0 * (3.0 * ELEMENTARY + 30.0)
            + 12.0 * n as f64
            + 2.0 * ELEMENTARY;
        if !resolved(ctx.limit, certificate, start_hazard, intensity, &kh) {
            return Ok(Stepped { deviation: (0.0, 0.0), unresolved: true, lost: None, readings: Vec::new(), photons: Vec::new(), fast_account: (0.0, 0.0), walked, hazard: start_hazard, jump_work, path: None, work: Work(work) });
        }
        // B: Ĥ₀ with the Doppler diagonal, D's terms.
        let mut g0 = matrix(n, mid.generator(0));
        for (s, d) in state_doppler.iter().enumerate() {
            g0[(s, s)] += C64::real(*d);
        }
        let mut terms = Vec::new();
        for k in 0..slots {
            let at = |node: &Node| matrix(n, node.generator(k));
            let c0 = (k > 0).then(|| at(&mid));
            let (c1, c2) = match &ends {
                Some((minus, plus)) => {
                    let (gm, g, gp) = (at(minus), at(&mid), at(plus));
                    let c1 = Mat { rows: n, cols: n, data: gp.data.iter().zip(&gm.data).map(|(a, b)| *a - *b).collect() };
                    let c2 = Mat { rows: n, cols: n, data: (0..n * n).map(|e| (gp.data[e] + gm.data[e] - g.data[e].scale(2.0)).scale(2.0)).collect() };
                    work += 4.0 * MOVED_C * (n * n) as f64;
                    (Some(c1), Some(c2))
                }
                None => (None, None),
            };
            if c0.is_none() && c1.is_none() {
                continue;
            }
            let partner = ctx.beats.get(k).and_then(|(_, p)| *p);
            terms.push(Term { coefficients: [c0, c1, c2], phase: at_middle[k], nu: nu[k], partner });
        }
        // The partners point at slots; the picture's terms are those kept, renumbered.
        let kept: Vec<usize> = (0..slots).filter(|&k| k > 0 || ends.is_some()).collect();
        for t in &mut terms {
            t.partner = t.partner.and_then(|p| kept.iter().position(|&k| k == p));
        }
        let (picture, w) = Picture::new(&g0, &ctx.blocks, terms, tau).map_err(|e| refuse(e, work))?;
        work += w.0;
        // The envelope bound's reached components, warm within this step alone.
        let mut amplitudes = vec![0.0_f64; n];
        let forms: Vec<&[C64]> = nodes.iter().flat_map(|node| (0..slots).flat_map(move |k| [node.gradient(0, k), node.gradient(1, k), node.gradient(2, k), node.decay(k)])).collect();
        let (bound, w) = picture.form_bound(&forms);
        work += w.0;
        let point_work = picture.point_work() + hazard_work + COMPLEX * ((1 + slots * nodes.len()) * n * n) as f64;
        const DEGREE: usize = 4;
        // The jumps' stream and threshold.
        let mut stream = Stream::new(ctx.seed, Purpose::Jump(state.jumps), ctx.trajectory);
        let mut log_threshold = stream.uniform().ln();
        work += ELEMENTARY;
        let (mut sums, w) = Sums::new(slots, nodes.len(), &ctx.pattern);
        work += w.0;
        // A panel's sums, made once a step and cleared panel after panel.
        let (mut part, w) = Sums::new(slots, nodes.len(), &ctx.pattern);
        work += w.0;
        let (mut s_a, mut x_a, mut law_a) = (-0.5, x0, state.log_norm);
        let (mut x_mid, mut jump_kick, mut photons) = (None, [0.0; 3], Vec::new());
        let mut readings = Vec::new();
        let mut next_stop = 0usize;
        let mut weighed = state.cut;
        let mut interpolated = 0.0_f64;
        let fraction = |t: f64| (t - tm) / tau;
        for &(lo, hi) in &[(-0.5, 0.0), (0.0, 0.5)] {
            if s_a < lo {
                s_a = lo;
            }
            while s_a < hi {
                let (skip, w) = picture.begin(s_a, hi, &x_a).map_err(|e| refuse(e, work))?;
                work += w.0;
                // The dense output's quintic, booked over the skip's width (spec §2): ∫x dt as the nodes' deviation.
                interpolated += skip.bound * (hi - s_a) * tau;
                let (bandwidth, w) = picture.envelope(&skip.z, hi - s_a, &mut amplitudes, &bound);
                work += w.0;
                let norm_a: f64 = x_a.iter().map(|c| c.norm_sqr()).sum();
                // The law at u from the known point nearest it (spec §5; T.report l.133: each Newton round integrates
                // only [u, u + δ]): its own panels over the piece between, oriented, the piece's points kept so that
                // the chain from the stretch's start to the root is the sums' quadrature as well (`Known`).
                let law_at = |knowns: &mut Vec<Known>, u: f64| -> (f64, f64, Work) {
                    if let Some(k) = knowns.iter().position(|k| k.u == u) {
                        let (law, mut c) = (knowns[k].law, 0.0);
                        if knowns[k].x.is_none() {
                            let (x, w) = picture.state_at(&skip, u);
                            c += w.0;
                            knowns[k].x = Some(x);
                        }
                        let x = knowns[k].x.as_ref().expect("taken");
                        return (law, tau * hazard(x, u), Work(c + hazard_work));
                    }
                    let near = (0..knowns.len()).min_by(|&a, &b| (knowns[a].u - u).abs().total_cmp(&(knowns[b].u - u).abs())).expect("the stretch's start is known");
                    let from = knowns[near].u;
                    let (sign, lo, hi) = if u >= from { (1.0, from, u) } else { (-1.0, u, from) };
                    let (panels, w0) = lay(lo, hi, tau, bandwidth, DEGREE, point_work);
                    if panels.count() as f64 * point_work > budget {
                        over.set(true);
                        return (f64::NEG_INFINITY, 1.0, w0);
                    }
                    let (points, w1) = panels.nodes();
                    let mut value = knowns[near].law;
                    let mut c = w0.0 + w1.0;
                    let mut kept = Vec::with_capacity(points.len());
                    for (s, wt) in points {
                        let (x, w) = picture.state_at(&skip, s);
                        value -= sign * wt * tau * hazard(&x, s);
                        c += w.0 + hazard_work;
                        kept.push((s, sign * wt, x));
                    }
                    let (x, w) = picture.state_at(&skip, u);
                    let rate = tau * hazard(&x, u);
                    knowns.push(Known { u, law: value, parent: near, points: kept, x: Some(x) });
                    (value, rate, Work(c + w.0 + hazard_work))
                };
                // The state at the stretch's end, taken once: the norm's guess there and the next stretch's start.
                let (x_hi, w) = picture.state_at(&skip, hi);
                work += w.0 + ELEMENTARY;
                let crossed = law_a + (x_hi.iter().map(|c| c.norm_sqr()).sum::<f64>() / norm_a).ln();
                let log_norm = |u: f64| -> (f64, Work) {
                    if u == hi {
                        return (crossed, Work(0.0));
                    }
                    let (x, w) = picture.state_at(&skip, u);
                    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
                    (law_a + (norm / norm_a).ln(), Work(w.0 + ELEMENTARY))
                };
                let law_start = law_a;
                // The search's known points: the stretch's start; a crossed panel's end with its points (edge 1).
                let mut knowns = vec![Known { u: s_a, law: law_a, parent: usize::MAX, points: Vec::new(), x: None }];
                // The kick's sums and the law on panels (spec §5 "time first, then the points"): where the norm has
                // not crossed the threshold by the stretch's end, one pass lays the panels, the law read at each
                // panel's end (edge 1); a panel the law crosses in is not taken, its root found within it.
                let mut found = None;
                let mut end = hi;
                let _pq = crate::prof::section(crate::prof::Id::Panels);
                let mut from = s_a;
                if crossed > log_threshold {
                    // The cut by cost (`cut::choose`): the groups' rule where it is exact and pays, else the flat one.
                    let flat = cut::flat_points(bandwidth, (hi - s_a) * tau, DEGREE);
                    let pair_work = COMPLEX * (2 + 2 * slots * nodes.len()) as f64 * (n * n) as f64;
                    let _pcc = crate::prof::section(crate::prof::Id::CutChoose);
                    let (chosen, carried, w) = cut::choose(&picture, &skip, hi, &amplitudes, &bound, (flat, bandwidth), point_work, pair_work, DEGREE, weighed);
                    weighed = carried;
                    drop(_pcc);
                    work += w.0;
                    let (panels, w) = lay(s_a, hi, tau, bandwidth, DEGREE, point_work);
                    work += w.0;
                    let planned = match &chosen {
                        Some(c) => (c.panels * c.points) as f64 * (point_work + (c.groups.len() * c.groups.len()) as f64 * pair_work),
                        None => panels.count() as f64 * point_work,
                    };
                    if work + planned > budget {
                        return Err(past(work));
                    }
                    let ends: Vec<f64> = match &chosen {
                        Some(c) => (1..=c.panels).map(|p| if p == c.panels { hi } else { s_a + (hi - s_a) * p as f64 / c.panels as f64 }).collect(),
                        None => panels.ends.clone(),
                    };
                    let (points, w1) = panels.nodes();
                    work += w1.0;
                    let mut k = 0usize;
                    let mut start = s_a;
                    for &panel_end in &ends {
                        work += part.clear().0;
                        let mut law = law_a;
                        let mut taken = Vec::new();
                        match &chosen {
                            None => {
                                let m = points.len() / panels.ends.len();
                                for &(s, wt) in &points[k..k + m] {
                                    if work > budget {
                                        return Err(past(work));
                                    }
                                    let (x, w) = picture.state_at(&skip, s);
                                    phases_into(&mut scratch, s);
                                    work += w.0 + part.add(wt * tau, &lag(s), &scratch, &x).0 + hazard_work;
                                    law -= wt * tau * hazard(&x, s);
                                    taken.push((s, wt, x));
                                }
                                k += m;
                            }
                            Some(c) => {
                                let _pc = crate::prof::section(crate::prof::Id::CutPanels);
                                let (centre, h) = (0.5 * (start + panel_end), 0.5 * (panel_end - start));
                                let rule = crate::quadrature::rule(c.points);
                                // Per (g, q, slot) the phase's weights on the panel's nodes.
                                let g = c.groups.len();
                                let mut weights: Vec<Vec<C64>> = Vec::with_capacity(g * g * slots);
                                for gi in 0..g {
                                    for qi in 0..g {
                                        for kk in 0..slots {
                                            let omega = c.centres[gi] - c.centres[qi] + nu[kk];
                                            let (pw, w) = cut::phase_weights(c.points, -omega * tau * h);
                                            work += w.0 + ELEMENTARY;
                                            let shift = C64::cis(-omega * tau * (centre - skip.a)) * at_middle[kk] * C64::cis(-nu[kk] * tau * skip.a);
                                            weights.push(pw.iter().map(|x| (*x * shift).scale(h)).collect());
                                        }
                                    }
                                }
                                for (i, &t) in rule.nodes.iter().enumerate() {
                                    if work > budget {
                                        return Err(past(work));
                                    }
                                    let s = centre + h * t;
                                    let (z, w) = picture.eigen_at(&skip, s);
                                    work += w.0;
                                    let parts: Vec<Vec<C64>> = c
                                        .groups
                                        .iter()
                                        .zip(&c.centres)
                                        .map(|(gr, &cg)| {
                                            let (v, w) = cut::demodulated(&picture, &z, gr, cg, s - skip.a);
                                            work += w.0;
                                            v
                                        })
                                        .collect();
                                    let norm: f64 = parts.iter().map(|v| v.iter().map(|c| c.norm_sqr()).sum::<f64>()).sum();
                                    let l = lag(s);
                                    for gi in 0..g {
                                        for qi in 0..g {
                                            for kk in 0..slots {
                                                let wgt = weights[(gi * g + qi) * slots + kk][i].scale(tau / norm);
                                                for (j, node) in nodes.iter().enumerate() {
                                                    let f = wgt.scale(l[j]);
                                                    if f == C64::ZERO {
                                                        continue;
                                                    }
                                                    part.add_outer(kk, j, f, &parts[gi], &parts[qi]);
                                                    law -= (f * bilinear(node.decay(kk), &parts[qi], &parts[gi])).re;
                                                }
                                            }
                                        }
                                    }
                                    work += pair_work * (g * g) as f64;
                                }
                            }
                        }
                        if law > log_threshold {
                            sums.merge(&part);
                            law_a = law;
                            from = panel_end;
                            start = panel_end;
                            continue;
                        }
                        // Edge 1: the root in this panel, by Newton back from its end; the panel's end known with its
                        // points (a flat panel's; a cut panel's are the groups', not the flat chain's).
                        knowns[0] = Known { u: from, law: law_a, parent: usize::MAX, points: Vec::new(), x: None };
                        if chosen.is_none() {
                            knowns.push(Known { u: panel_end, law, parent: 0, points: taken, x: None });
                        }
                        let _pj = crate::prof::section(crate::prof::Id::JumpSearch);
                        let (root, w) = find(from, panel_end, log_threshold, &mut |u| law_at(&mut knowns, u), &mut |_| (f64::NEG_INFINITY, Work(0.0)));
                        drop(_pj);
                        work += w.0;
                        if over.get() {
                            return Err(past(work));
                        }
                        found = root;
                        end = root.map_or(panel_end, |j| j.u);
                        break;
                    }
                } else {
                    let _pj = crate::prof::section(crate::prof::Id::JumpSearch);
                    let (root, w) = find(s_a, hi, log_threshold, &mut |u| law_at(&mut knowns, u), &mut |u| log_norm(u));
                    drop(_pj);
                    work += w.0;
                    if over.get() {
                        return Err(past(work));
                    }
                    found = root;
                    end = root.map_or(hi, |j| j.u);
                }
                // The end's state: the stretch's own, or the known point's the search left there.
                let mut x_end = (found.is_none() && end == hi).then(|| x_hi.clone());
                let chain = (from < end).then(|| knowns.iter().rposition(|k| k.u == end)).flatten();
                if let Some(last) = chain {
                    // The chain from the end back to `from`: every piece's oriented points into the sums.
                    let mut k = last;
                    while k != usize::MAX {
                        for (s, wt, x) in &knowns[k].points {
                            phases_into(&mut scratch, *s);
                            work += sums.add(wt * tau, &lag(*s), &scratch, x).0;
                        }
                        k = knowns[k].parent;
                    }
                    law_a = knowns[last].law;
                    if x_end.is_none() {
                        x_end = knowns[last].x.take();
                    }
                } else if from < end {
                    let (panels, w) = lay(from, end, tau, bandwidth, DEGREE, point_work);
                    if work + panels.count() as f64 * point_work > budget {
                        return Err(past(work + w.0));
                    }
                    let (points, w1) = panels.nodes();
                    work += w.0 + w1.0;
                    for (s, wt) in points {
                        let (x, w) = picture.state_at(&skip, s);
                        phases_into(&mut scratch, s);
                        work += w.0 + sums.add(wt * tau, &lag(s), &scratch, &x).0 + hazard_work;
                        law_a -= wt * tau * hazard(&x, s);
                    }
                }
                drop(_pq);
                // The readings in this stretch, bystanders.
                while next_stop < stops.len() && fraction(stops[next_stop]) <= end {
                    let s = fraction(stops[next_stop]).max(s_a);
                    let (x, w) = picture.state_at(&skip, s);
                    let (rows, lifted, w1) = ctx.rows(&mid, &x);
                    work += w.0 + w1.0;
                    // The law at the reading: the stretch's start less the hazard's integral to it.
                    let mut law = law_start;
                    if s > s_a {
                        let (panels, w0) = lay(s_a, s, tau, bandwidth, DEGREE, point_work);
                        if work + panels.count() as f64 * point_work > budget {
                            return Err(past(work + w0.0));
                        }
                        let (points, w1) = panels.nodes();
                        work += w0.0 + w1.0;
                        for (u, wt) in points {
                            let (y, w) = picture.state_at(&skip, u);
                            law -= wt * tau * hazard(&y, u);
                            work += w.0 + hazard_work;
                        }
                    }
                    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
                    let psi: Vec<C64> = to_psi(&x, s).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
                    readings.push(Bystander { t: stops[next_stop], rows, lifted, psi, jumps: state.jumps, log_norm: law });
                    next_stop += 1;
                }
                let x_end = match x_end {
                    Some(x) => x,
                    None => {
                        let (x, w) = picture.state_at(&skip, end);
                        work += w.0;
                        x
                    }
                };
                if !x_end.iter().all(|c| c.re.is_finite() && c.im.is_finite()) {
                    return Err(refuse("the propagated state is not a number".into(), work));
                }
                match found {
                    None => {
                        x_a = x_end;
                        s_a = hi;
                    }
                    Some(j) => {
                        phases_into(&mut scratch, j.u);
                        let (channels, w) = channels_at(&ctx.channels, &nodes, &lag(j.u)[..nodes.len()], &scratch);
                        work += w.0;
                        let _pe = crate::prof::section(crate::prof::Id::JumpPhoton);
                        let (photon, w) = emit(&channels, model.classes(), model.atom().lab_map(), &x_end, &mut stream).map_err(StepError::Failed)?;
                        drop(_pe);
                        work += w.0;
                        for a in 0..3 {
                            jump_kick[a] += photon.recoil[a] + photon.absorbed[a];
                        }
                        photons.push(photon.wave_number);
                        state.jumps += 1;
                        stream = Stream::new(ctx.seed, Purpose::Jump(state.jumps), ctx.trajectory);
                        log_threshold = stream.uniform().ln();
                        x_a = photon.state;
                        law_a = 0.0;
                        // CHECK8 research (default off): the order pair's slip at the landing (order 4).
                        if crate::check8::on() {
                            if let Some((y, ln)) = crate::check8::slip(&x_a) {
                                x_a = y;
                                law_a = ln;
                            }
                        }
                        weighed = None;
                        s_a = j.u;
                        // The loss, a first passage after the jump, at r_h.
                        // The ground populations of the landing state itself (P's ground states; no lift: only a reading step has one).
                        let at_jump: Vec3 = std::array::from_fn(|a| kh[a] + jump_kick[a]);
                        let (loss, w1) = model.scene().loss_energy(&ctx.depths, &rh, &at_jump, &ctx.ground_populations(&x_a));
                        work += w1.0 + ELEMENTARY + 4.0 * n as f64;
                        if loss.energy > loss.escape {
                            let t = tm + tau * j.u;
                            *state = State { t, r: rh, kappa: at_jump, psi: to_psi(&x_a, j.u), jumps: state.jumps, log_norm: 0.0, cut: None, pending: state.pending };
                            // The step before the jump on the reference flow alone (the windows and readings take it).
                            let path = Path { reference, t0, tau, r0: r_start, kappa0: kappa_start, drive: [0.0; 3], factor: [[0.0; 3]; 3], increment: [0.0; 3], moment: [0.0; 3], hbar_over_mass: hm };
                            return Ok(Stepped { deviation: deviation(&nodes, tau, interpolated + interp_booked), unresolved: false, lost: Some(t), readings, photons, fast_account: (0.0, 0.0), walked, hazard: start_hazard, jump_work, path: Some(path), work: Work(work) });
                        }
                    }
                }
            }
            if lo == -0.5 {
                x_mid = Some(x_a.clone());
            }
        }
        // Every stop of the step is read: one at the step's end (or a rounding past it) is read on the end state.
        if next_stop < stops.len() {
            let (rows, lifted, w) = ctx.rows(&mid, &x_a);
            work += w.0;
            let norm: f64 = x_a.iter().map(|c| c.norm_sqr()).sum();
            let psi: Vec<C64> = to_psi(&x_a, 0.5).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
            for &t in &stops[next_stop..] {
                readings.push(Bystander { t, rows: rows.clone(), lifted, psi: psi.clone(), jumps: state.jumps, log_norm: law_a });
            }
        }
        // The kick at r_h.
        let _pk = crate::prof::section(crate::prof::Id::Kick);
        let (dk, w) = kick(&sums, &|i, k, j| nodes[j].gradient(i, k), &reference_gradient, tau);
        drop(_pk);
        work += w.0;
        // The diffusion on the middle state.
        let x_m = x_mid.expect("the middle is passed");
        let (channels, w) = channels_at(&ctx.channels, &[&mid], &[1.0], &at_middle);
        work += w.0;
        // The channels' second moment, the node's (`Probes::gradient`).
        let (gradient, w) = mid.gradient_moment(&at_middle, &x_m);
        work += w.0;
        // The explicit model's fast part: the probes F_tot on each node at its own time, K_f by the folds.
        let mut fast_k: Option<([Herm; 3], [Mat; 3])> = None;
        let mut fast_account = (0.0, 0.0);
        if let Some((minus, plus)) = &ends {
            let beat = nu.iter().map(|v| v.abs()).fold(0.0, f64::max);
            let _pk = crate::prof::section(crate::prof::Id::KfTotal);
            // LIMIT_S part 2: the one place both steps take the fast part from (`explicit_fast_part`)
            let xf = motion_core::kt::rdtsc();
            let (k, account) = explicit_fast_part([minus, &mid, plus], [t0, tm, t0 + tau], &beats, &ctx.blocks, v, &state_doppler, beat, tau, &mut work)?;
            if KT16.load(std::sync::atomic::Ordering::Relaxed) {
                // LIMIT_S part 8 (diagnostic): the existing step's fast part, TSC cycles
                EXT_FAST.with(|c| c.set(c.get() + motion_core::kt::rdtsc().wrapping_sub(xf)));
            }
            fast_account = account;
            fast_k = Some(k);
        }
        let fast = fast_k.as_ref().map(|(k, f)| (k, f));
        let (mut rate, drift, mut scale, w) = diffusion(&channels, model.classes(), &gradient, fast, &x_m);
        work += w.0;
        // LIMIT_S research (`noise::pending_on`, LIMIT_N2 §5): the fast part's non-positive part kept pending.
        let mut pending_end = state.pending;
        if fast.is_some() && crate::noise::pending_on() {
            let within = crate::noise::LAST_WITHIN.with(|c| c.get());
            let cov: motion_core::Mat3 = std::array::from_fn(|a| std::array::from_fn(|b| state.pending[a][b] + tau * within[a][b]));
            let (drawn, pending) = crate::noise::split3(&cov);
            for a in 0..3 {
                for b in 0..3 {
                    rate[a][b] += drawn[a][b] / tau - within[a][b];
                }
                scale = scale.max(drawn[a][a] / tau);
            }
            // part 2: the tests' sums (LIMIT_N2 §5.6): what is drawn and kept against τW
            crate::noise::NX_SUMS.with(|c| {
                let mut x = c.get();
                x[0] += tau * within[2][2];
                x[1] += drawn[2][2];
                x[2] += pending[2][2] - state.pending[2][2];
                // the split's rounding is relative to what it splits, pending + τW
                let size = (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).map(|(a, b)| (tau * within[a][b]).abs().max(cov[a][b].abs())).fold(0.0, f64::max);
                let off = (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).map(|(a, b)| (drawn[a][b] + pending[a][b] - state.pending[a][b] - tau * within[a][b]).abs()).fold(0.0, f64::max);
                if size > 0.0 {
                    x[3] = x[3].max(off / size);
                }
                c.set(x);
            });
            pending_end = pending;
            work += 600.0;
        }
        let (lambda, w) = if fast.is_some() && crate::noise::pending_on() {
            crate::noise::factor_strict(&rate, scale, 4 * n + 13).map_err(|least| refuse(format!("the diffusion's rate is not positive semidefinite (least eigenvalue {least:.3e})"), work))?
        } else {
            factor(&rate, scale, 4 * n + 13)
        };
        if fast.is_some() && crate::noise::NX_RECORD.load(std::sync::atomic::Ordering::Relaxed) {
            crate::noise::NX_SUMS.with(|c| {
                let mut x = c.get();
                x[4] += tau * (0..3).map(|k| lambda[2][k] * lambda[2][k]).sum::<f64>();
                x[5] += tau;
                c.set(x);
            });
        }
        work += w.0;
        let _pb = crate::prof::section(crate::prof::Id::Brownian);
        let (dw, dz, w) = brownian.increment(t0, t0 + tau);
        work += w.0;
        drop(_pb);
        let (push, shift) = spreading(&reference, hm, tau, &through(&lambda, &dw), &through(&lambda, &dz));
        work += 6.0 * ELEMENTARY + 60.0;
        let change: Vec3 = std::array::from_fn(|a| dk[a] + jump_kick[a] + tau * drift[a] + push[a]);
        let k_mid: Vec3 = std::array::from_fn(|a| kh[a] + change[a]);
        let r_mid: Vec3 = std::array::from_fn(|a| rh[a] - hm * shift[a]);
        let (r1, k1, w) = reference.flow(&r_mid, &k_mid, half, hm);
        work += w.0;
        let psi = to_psi(&x_a, 0.5);
        let norm: f64 = psi.iter().map(|c| c.norm_sqr()).sum();
        if !(norm > 0.0 && norm.is_finite()) || !r1.iter().chain(&k1).all(|x| x.is_finite()) {
            return Err(refuse("the step's end is not a number".into(), work));
        }
        let scale = 1.0 / norm.sqrt();
        let path = Path {
            reference,
            t0,
            tau,
            r0: state.r,
            kappa0: state.kappa,
            drive: change.map(|c| c / tau),
            factor: lambda,
            increment: dw,
            moment: dz,
            hbar_over_mass: hm,
        };
        *state = State { t: t0 + tau, r: r1, kappa: k1, psi: psi.iter().map(|c| c.scale(scale)).collect(), jumps: state.jumps, log_norm: law_a, cut: weighed, pending: pending_end };
        work += n as f64 * (ELEMENTARY + 2.0 * COMPLEX);
        Ok(Stepped { deviation: deviation(&nodes, tau, interpolated + interp_booked), unresolved: false, lost: None, readings, photons, fast_account, walked, hazard: start_hazard, jump_work, path: Some(path), work: Work(work) })
    }
}

/// A complex move.
const MOVED_C: f64 = motion_core::MOVED;

/// The step's largest node deviation times τ, and the dense output's quintic over its skips (`interpolated`, ∫ of the
/// bound relative to the state, spec §2), added to both.
fn deviation(nodes: &[&Node], tau: f64, interpolated: f64) -> (f64, f64) {
    let (mut p, mut t) = (0.0_f64, 0.0_f64);
    for node in nodes {
        let [x_pop, x_t] = node.deviation();
        p = p.max(x_pop);
        t = t.max(x_t);
    }
    (p * tau + interpolated, t * tau + interpolated)
}


/// A point the jump search knows the law at (spec §5): its step fraction, the law, the known point it was integrated
/// from (`usize::MAX`: the stretch's start), the piece's points with their oriented weights and states, and the state
/// at it where taken. The chain of parents from a point back to the start tiles [start, u] by oriented pieces, each
/// to round-off, so the law and the sums read on it are the quadrature of the whole.
struct Known {
    u: f64,
    law: f64,
    parent: usize,
    points: Vec<(f64, f64, Vec<C64>)>,
    x: Option<Vec<C64>>,
}

/// LIMIT_S part 4 (`LIMS_INTERPB=1`): book the three nodes' quadratic in s along the step's path.
pub(crate) static INTERP_BOOK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT_S part 4: a bound (rad, relative state error) on the step's error from taking each slot's generator along the
/// path as the quadratic through the three nodes at s = −½, 0, ½ (s = t/τ − ½), from the nodes' own data: each node
/// also holds ∂_i G_k, so the path slope τ v·∇G_k at each node is known. The quadratic q misses the slopes by δ_j; the
/// quintic Hermite interpolant H through values and slopes is H = q + ω₃·ρ (ω₃ = s³ − s/4, zero at the nodes, ω₃' = ½,
/// −¼, ½ there) with ρ the quadratic through ρ_j = δ_j/ω₃'(s_j). |G − q| ≈ |ω₃ρ| (the embedded pair: the Hermite
/// interpolant is three orders better); the bound is Σ_slots max_s max_e |ω₃(s)ρ_e(s)|·τ (the same measure as the
/// truth test `LIMS_INTERP`). The one implementation both steps book. Work: ~ 12·slots·n² flops.
pub(crate) fn interp_bound(nodes: &[&Node], slots: usize, v: &Vec3, tau: f64) -> f64 {
    if nodes.len() != 3 {
        return 0.0;
    }
    let n = nodes[1].dimension();
    const S: [f64; 7] = [-0.4, -0.2887, -0.15, 0.0, 0.15, 0.2887, 0.4];
    let mut total = 0.0;
    for k in 0..slots {
        let g: [&[C64]; 3] = std::array::from_fn(|j| nodes[j].generator(k));
        let grad: [[&[C64]; 3]; 3] = std::array::from_fn(|j| std::array::from_fn(|i| nodes[j].gradient(i, k)));
        let mut most = 0.0f64;
        for e in 0..n * n {
            let (gm, g0, gp) = (g[0][e], g[1][e], g[2][e]);
            // q(s) = g0 + c1 s + c2 s², q'(s) = c1 + 2 c2 s
            let c1 = gp - gm;
            let c2 = (gp + gm - g0.scale(2.0)).scale(2.0);
            let slope = |j: usize| -> C64 { (0..3).fold(C64::ZERO, |acc, i| acc + grad[j][i][e].scale(v[i] * tau)) };
            let d: [C64; 3] = [slope(0) - (c1 - c2), slope(1) - c1, slope(2) - (c1 + c2)];
            if d.iter().all(|z| *z == C64::ZERO) {
                continue;
            }
            let r = [d[0].scale(2.0), d[1].scale(-4.0), d[2].scale(2.0)];
            for &s in &S {
                let l = [2.0 * s * s - s, 1.0 - 4.0 * s * s, 2.0 * s * s + s];
                let rho = r[0].scale(l[0]) + r[1].scale(l[1]) + r[2].scale(l[2]);
                most = most.max((rho.scale(s * s * s - 0.25 * s)).abs());
            }
        }
        total += most;
    }
    total * tau
}

/// A model node, timed under the `prof` feature.
fn node_at(model: &Model, r: &Vec3, kappa: &Vec3, t: f64, making: Making) -> Result<NodeRef, String> {
    let _p = crate::prof::section(crate::prof::Id::Node);
    let _kt = motion_core::kt::enter(motion_core::kt::STEP_NODE);
    model.node(*r, *kappa, t, making)
}

include!("limit_f_step.rs");
include!("limit_s_explicit.rs");
