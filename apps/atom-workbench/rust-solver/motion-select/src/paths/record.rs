//! The value variant's scan record and the temperature's two backward sweeps per axis that read it alone (spec
//! `16_refold_paths.md` §9.6, §9.9; `17_select.md` §2.3).
//!
//! Per visited node the record holds: the cell's propagation U in two halves (from the boundary before the node to it,
//! and from it to the boundary after), the hand-over T to the next node (§9.6), on the node's coordinates the force
//! covectors f_a and the J_lin sources src_a on them (3 + 3); the loss energy, the trap's force
//! and curvature, the path's velocity, D_loc and F̄ there. The jumps' force fluctuation past J_lin (J_M) is neither
//! read nor booked, as the prototype's and V3's (impl-s select.rs l.139–152; the coordinator's decision of
//! 2026-11-26): no bound of it, so neither ρ_lab's force variance nor the forms of Var_ρ(y) are kept.
//!
//! The sweeps (17 §2.3): y_a(u) = ∫_u^L R_a(s, u)·F_tot,a(s)ᵀ·𝒰(s, u) ds through the nodes' maps
//! U_in(k + 1)·T_k·U_out(k), R_a(s, u) = Φ_κy(s)·(−Φ_yκ(u)) + Φ_κκ(s)·Φ_yy(u) (det Φ = 1, two separable terms, so two
//! sweeps per axis); J_lin(u) = 2·Re y_a(u)·src_a(u).

use super::cell::{tangent, times};
use super::parts::{slow_functionals, take};
use super::read::Read;
use super::site::{Kind, Site, V};
use motion_core::units::KT_PER_UK;
use motion_core::{Mat, Vec3, Work, C64, COMPLEX};
use motion_model::Model;

/// A record's map in its path's block (`Maps`): where its entries start, and its shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MapAt {
    start: usize,
    rows: usize,
    cols: usize,
}

/// One path's records' maps (U_in, U_out, T) in one block, written in turn as the scan makes them: the path's maps
/// let go at once, not some tens of thousands of k × k blocks one by one (PGC3D's selection: 8.1 s of its 8.3 s
/// of freeing at its end were these blocks, 21 000 a model). What a record no longer holds stays in the block
/// until the path is let go.
#[derive(Clone, Debug, Default)]
pub(crate) struct Maps {
    data: Vec<C64>,
}

impl Maps {
    /// `m` written at the block's end; where it stands.
    pub(crate) fn put(&mut self, m: &Mat) -> MapAt {
        let start = self.data.len();
        self.data.extend_from_slice(&m.data);
        MapAt { start, rows: m.rows, cols: m.cols }
    }
    /// The map at `at` into `out` (shaped on its own buffer).
    fn read_into(&self, at: MapAt, out: &mut Mat) {
        out.rows = at.rows;
        out.cols = at.cols;
        out.data.clear();
        out.data.extend_from_slice(&self.data[at.start..at.start + at.rows * at.cols]);
    }
    /// `other`'s maps written after this block's; how far they moved (the offset to add to their `MapAt`s).
    pub(crate) fn append(&mut self, other: Maps) -> usize {
        let shift = self.data.len();
        self.data.extend_from_slice(&other.data);
        shift
    }
}

impl MapAt {
    /// The map moved by `shift` (`Maps::append`).
    pub(crate) fn moved(self, shift: usize) -> MapAt {
        MapAt { start: self.start + shift, ..self }
    }
}

impl Record {
    /// The record with its maps moved by `shift` (`Maps::append`).
    pub(crate) fn moved(mut self, shift: usize) -> Record {
        for m in [&mut self.u_in, &mut self.u_out, &mut self.hand] {
            *m = m.map(|a| a.moved(shift));
        }
        self
    }
}

/// One visited node's record (module text).
#[derive(Clone, Debug)]
pub(crate) struct Record {
    pub t: f64,
    /// From the boundary before the node to it, and from it to the boundary after (none at the path's ends), in the
    /// path's block (`Maps`).
    pub u_in: Option<MapAt>,
    pub u_out: Option<MapAt>,
    /// The hand-over to the next node, in the path's block.
    pub hand: Option<MapAt>,
    pub force: [Vec<C64>; 3],
    pub source: [Vec<C64>; 3],
    /// LIMIT-Y (ZLC_YJF): the coherent force's source F_a rho - tr(F_a rho) rho on the same places.
    pub source_f: Option<[Vec<C64>; 3]>,
    /// LIMIT-Y (ZLC_YJF): the jump source on the dual's slow coordinates.
    pub source_jc: Option<[Vec<C64>; 3]>,
    pub energy: f64,
    pub trap_force: Vec3,
    pub curvature: Vec3,
    pub velocity: Vec3,
    pub diffusion: Vec3,
    pub mean_force: Vec3,
}

/// The places a site's coordinates stand for: P's on the slow block, every place on the whole sector.
fn places(site: &Site) -> Vec<usize> {
    match &site.kind {
        Kind::Slow(s) => s.p().to_vec(),
        Kind::Whole(_) => (0..site.sector.dimension).collect(),
    }
}

/// The record at a site of the value variant's reading (module text); its U and T filled in by the scan. Work: the
/// covectors', the sources' and the scene's, counted.
pub(crate) fn record(site: &Site, read: &Read, rho: &Mat, model: &Model) -> (Record, Work) {
    let mut work = Work::default();
    let force: [Vec<C64>; 3] = match &site.pre_force {
        // LIMIT-Y2 (ZLC_YPRE): made with the node (its work booked there).
        Some(f) => f.clone(),
        None => covectors_lifted(site, &mut work),
    };
    record_rest(site, read, rho, model, force, work)
}

/// The record's force covectors on V's lift as the record makes them (the lift, then `force_covectors`). Work: counted.
pub(crate) fn covectors_lifted(site: &Site, work: &mut Work) -> [Vec<C64>; 3] {
    let z = match &site.kind {
        Kind::Slow(s) => Some(s.lift(V, 0.0, work)),
        Kind::Whole(_) => None,
    };
    force_covectors(site, z.as_ref(), work)
}

/// The record's force covectors on V's lift (one product F_Q·Z). Work: counted.
pub(crate) fn force_covectors(site: &Site, z: Option<&Mat>, work: &mut Work) -> [Vec<C64>; 3] {
    let probes = site.lab.force.as_ref().expect("a scanned node holds its probes");
    let fs: Vec<Vec<C64>> = (0..3)
        .map(|a| {
            let (f, w) = site.sector.functional(&probes[a]);
            *work += w;
            f
        })
        .collect();
    let fs = match (&site.kind, z) {
        (Kind::Slow(s), Some(z)) => slow_functionals(&fs, s.p(), &s.q, z, work),
        _ => fs,
    };
    fs.try_into().expect("three axes")
}

fn record_rest(site: &Site, read: &Read, rho: &Mat, model: &Model, force: [Vec<C64>; 3], mut work: Work) -> (Record, Work) {
    let n = rho.rows;
    let probes = site.lab.force.as_ref().expect("a scanned node holds its probes");
    let at = places(site);
    // The J_lin sources src_a = Σ_c b_c,a·L_cρL_c† − (Σ_c b_c,a·λ_c)·ρ: each channel's kick (its three axes at once)
    // and L_cρL_c† (no axis in it) made once.
    let mut src = [Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n)];
    let mut mean = [0.0; 3];
    // Per channel one product A = ρL†, and L_cρL_c† = L·A from it; its rate tr(LρL†) = tr(L·A) and its kick
    // b_a = Im tr(ρL†∂_aL)/rate = Im tr(∂_aL·A)/rate (cyclic) as traces of A -- two n³ a channel, not `lab::kick`'s four
    // and the source's two.
    for j in &site.lab.jumps {
        // On the jump's nonzeros (round 18), each sum as the product kernel makes it on the dense matrices.
        let (a_mat, w1) = j.mul_adjoint(rho);
        let (lrl, w2) = j.mul(None, &a_mat);
        work += w1 + w2;
        let rate = j.trace_with(None, &a_mat, &mut work).re;
        let mut bk = [0.0; 3];
        if rate > 0.0 {
            for (a, b) in bk.iter_mut().enumerate() {
                *b = j.trace_with(Some(a), &a_mat, &mut work).im / rate;
            }
        }
        for a in 0..3 {
            mean[a] += bk[a] * rate;
            work += src[a].add_scaled(C64::real(bk[a]), &lrl);
        }
    }
    let source = [0, 1, 2].map(|a| {
        work += src[a].add_scaled(C64::real(-mean[a]), rho);
        if std::env::var("ZLC_REC2").is_ok() {
            // LIMIT-G round 9: the source on P's places alone (the sweeps read no other).
            let (v, w) = site.sector.embed_at(&src[a], &at);
            work += w;
            if std::env::var("ZLC_NODE2CHECK").is_ok() {
                let (wv, _) = site.sector.embed(&src[a]);
                let full = take(&wv, &at);
                let (d, m) = full.iter().zip(&v).fold((0.0f64, 0.0f64), |(d, m), (x, y)| (d.max((*x - *y).norm_sqr().sqrt()), m.max(x.norm_sqr().sqrt())));
                crate::study::check("REC2 source", d, m);
            }
            return v;
        }
        let (wv, w) = site.sector.embed(&src[a]);
        work += w;
        take(&wv, &at)
    });
    // The slow coordinates of a sector vector by the dual: v_P - Y v_Q (first order of (I - YX)^-1(v_P - Y v_Q)).
    let slow_of = |m: &Mat| -> Option<Vec<C64>> {
        let (Kind::Slow(s), Some(d)) = (&site.kind, site.dual.as_ref()) else { return None };
        let (v, _) = site.sector.embed(m);
        let p = s.p();
        Some((0..p.len()).map(|i| { let mut x = v[p[i]]; for (j, &qj) in s.q.iter().enumerate() { x = x - d.y[(i, j)] * v[qj]; } x }).collect())
    };
    let yjf = std::env::var("ZLC_YJF").is_ok();
    let source_f = if yjf {
        let f: Vec<Option<Vec<C64>>> = (0..3).map(|a| {
            let (mut fr, _) = Mat::mul(&probes[a], rho);
            let tr: C64 = (0..n).fold(C64::ZERO, |s, i| s + fr[(i, i)]);
            let _ = fr.add_scaled(C64::ZERO - tr, rho);
            slow_of(&fr)
        }).collect();
        if f.iter().all(|x| x.is_some()) { let mut it = f.into_iter().map(|x| x.unwrap()); Some([it.next().unwrap(), it.next().unwrap(), it.next().unwrap()]) } else { None }
    } else {
        None
    };
    let source_jc = if yjf {
        let f: Vec<Option<Vec<C64>>> = (0..3).map(|a| slow_of(&src[a])).collect();
        if f.iter().all(|x| x.is_some()) { let mut it = f.into_iter().map(|x| x.unwrap()); Some([it.next().unwrap(), it.next().unwrap(), it.next().unwrap()]) } else { None }
    } else {
        None
    };
    let depths = model.depths();
    let (loss, w) = model.scene().loss_energy(&depths, &site.r, &site.kappa, &read.populations);
    work += w;
    let (wells, w) = model.scene().trap_potential(&depths, &site.r);
    work += w;
    let mut trap_force = [0.0; 3];
    let mut curvature = [0.0; 3];
    for (well, &pg) in wells.iter().zip(read.populations.iter()) {
        for a in 0..3 {
            trap_force[a] -= pg * well.gradient[a];
            curvature[a] += pg * well.hessian[a][a];
        }
    }
    let record = Record {
        t: site.t,
        u_in: None,
        u_out: None,
        hand: None,
        force,
        source,
        source_f,
        source_jc,
        energy: loss.energy,
        trap_force,
        curvature,
        velocity: site.v,
        diffusion: read.diffusion,
        mean_force: read.force,
    };
    (record, work)
}

/// What the temperature reads per recorded node and axis (17 §2.3), µK/µs: H_a = (ħ/m)(2D_loc + J_lin)/k_B, W_a =
/// 2v_aF̄_a/k_B.
pub(crate) struct Sweep {
    pub heating: Vec<Vec3>,
    pub power: Vec<Vec3>,
    /// LIMIT-Y (ZLC_YJF): (ħ/m)·J_lin,a/k_B and (ħ/m)·J_F,a/k_B per record (µK/µs).
    pub jlin: Vec<Vec3>,
    pub jf: Vec<Vec3>,
    pub jlc: Vec<Vec3>,
}

/// The caller's buffers of a step's map (`step`): the three maps read from the block, the half and the map.
#[derive(Default)]
struct StepBuffers {
    out: Mat,
    hand: Mat,
    inn: Mat,
    half: Mat,
    map: Mat,
}

/// The map from record k's coordinates to record k + 1's, U_in(k + 1)·T_k·U_out(k), into `b.map` (T_k·U_out(k) into
/// `b.half` on the way), the three maps read from the path's block `maps`: on the caller's buffers. Precondition:
/// both records hold their maps (`sweep` checks, and counts the two products' work in the records' order, as the
/// maps once made first did).
fn step(a: &Record, b: &Record, maps: &Maps, buf: &mut StepBuffers) {
    let (Some(out), Some(hand), Some(inn)) = (a.u_out, a.hand, b.u_in) else { unreachable!("checked by sweep") };
    maps.read_into(out, &mut buf.out);
    maps.read_into(hand, &mut buf.hand);
    maps.read_into(inn, &mut buf.inn);
    Mat::mul_into(&buf.hand, &buf.out, &mut buf.half);
    Mat::mul_into(&buf.inn, &buf.half, &mut buf.map);
}

/// The two backward sweeps per axis over consecutive records (module text), read where they stand (no copy). Each
/// step's map made where the sweep reaches it, on two buffers (it is read there alone). Work: the maps' and the
/// sweeps', counted.
pub(crate) fn sweep<R: std::borrow::Borrow<Record>>(records: &[R], maps: &Maps, hbar_over_mass: f64) -> Result<(Sweep, Work), String> {
    let records: Vec<&Record> = records.iter().map(|r| r.borrow()).collect();
    let mut work = Work::default();
    let hm = hbar_over_mass;
    let m = records.len();
    let t: Vec<f64> = records.iter().map(|r| r.t).collect();
    let weight: Vec<f64> = (0..m)
        .map(|k| {
            let lo = if k > 0 { t[k - 1] } else { t[k] };
            let hi = if k + 1 < m { t[k + 1] } else { t[k] };
            0.5 * (hi - lo)
        })
        .collect();
    // Every record but the last holds its maps (a missing one refused before any sweep), the two products' work
    // as `Mat::mul` counts it (n·k·m `COMPLEX` each), in the records' order.
    // LIMIT-K round 4 (ZLC_KPROTO): the prototype's reference records hold no maps -- its J_lin is nought.
    let nojlin = crate::study::nojlin() || ((std::env::var("ZLC_KPROTO").is_ok() || std::env::var("ZLC_KREFNOJLIN").is_ok()) && records.iter().any(|r| r.u_out.is_none() && r.hand.is_none() && r.u_in.is_none() && r.source[0].is_empty()));
    for k in 0..m.saturating_sub(1) {
        let (a, b) = (records[k], records[k + 1]);
        if nojlin {
            break;
        }
        let (Some(out), Some(hand), Some(inn)) = (a.u_out, a.hand, b.u_in) else { return Err("a record without its maps".into()) };
        work += Work((hand.rows * hand.cols * out.cols) as f64 * COMPLEX) + Work((inn.rows * inn.cols * out.cols) as f64 * COMPLEX);
    }
    let mut buf = StepBuffers::default();
    let mut phi = vec![[[[1.0, 0.0], [0.0, 1.0]]; 3]; m];
    for k in 1..m {
        for a in 0..3 {
            phi[k][a] = times(&tangent(records[k - 1].curvature[a], t[k] - t[k - 1], hm), &phi[k - 1][a]);
        }
    }
    let mut heating = vec![[0.0; 3]; m];
    let mut power = vec![[0.0; 3]; m];
    let mut jl_out = vec![[0.0; 3]; m];
    let mut jf_out = vec![[0.0; 3]; m];
    let mut jlc_out = vec![[0.0; 3]; m];
    for (k, r) in records.iter().enumerate() {
        for a in 0..3 {
            power[k][a] = 2.0 * r.velocity[a] * r.mean_force[a] / KT_PER_UK;
        }
    }
    // The six backward vectors (three axes, two each) as the rows of one matrix: one product a record.
    let mut z: Option<Mat> = None;
    for k in (0..m).rev() {
        let r = &records[k];
        let dim = r.source[0].len();
        let later = match (&z, k + 1 < m && !nojlin) {
            (Some(z), true) => {
                step(records[k], records[k + 1], maps, &mut buf);
                let (p, w) = Mat::mul(z, &buf.map);
                work += w;
                p
            }
            _ => Mat::zeros(6, dim),
        };
        let row = |i: usize| &later.data[i * dim..(i + 1) * dim];
        let mut zn = Mat::zeros(6, dim);
        for a in 0..3 {
            let (b1, b2) = (-phi[k][a][0][1], phi[k][a][0][0]);
            let y: Vec<C64> = row(2 * a).iter().zip(row(2 * a + 1)).map(|(x, w)| x.scale(b1) + w.scale(b2)).collect();
            let mut j_lin = C64::ZERO;
            for (yi, si) in y.iter().zip(&r.source[a]) {
                j_lin = j_lin.mul_add(*yi, *si);
            }
            work += Work(COMPLEX * dim as f64);
            heating[k][a] = hm * (2.0 * r.diffusion[a] + 2.0 * j_lin.re) / KT_PER_UK;
            jl_out[k][a] = hm * 2.0 * j_lin.re / KT_PER_UK;
            if let Some(sf) = &r.source_f {
                let mut j_f = C64::ZERO;
                for (yi, si) in y.iter().zip(&sf[a]) {
                    j_f = j_f.mul_add(*yi, *si);
                }
                jf_out[k][a] = hm * 2.0 * j_f.re / KT_PER_UK;
            }
            if let Some(sj) = &r.source_jc {
                let mut j_c = C64::ZERO;
                for (yi, si) in y.iter().zip(&sj[a]) {
                    j_c = j_c.mul_add(*yi, *si);
                }
                jlc_out[k][a] = hm * 2.0 * j_c.re / KT_PER_UK;
            }
            for (j, alpha) in [phi[k][a][1][0], phi[k][a][1][1]].into_iter().enumerate() {
                let out = &mut zn.data[(2 * a + j) * dim..(2 * a + j + 1) * dim];
                for ((o, f), l) in out.iter_mut().zip(&r.force[a]).zip(row(2 * a + j)) {
                    *o = f.scale(alpha * weight[k]) + *l;
                }
            }
        }
        z = Some(zn);
    }
    Ok((Sweep { heating, power, jlin: jl_out, jf: jf_out, jlc: jlc_out }, work))
}
