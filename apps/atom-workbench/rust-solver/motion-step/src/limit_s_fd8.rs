//! LIMIT_S part 8 (`LIMS_FD8=1` with `LIMS_FDRESS=1`, default off): the dressed quadrature of part 7
//! (`limit_s_fdress`) at its arithmetic. The same quantities in the same order of approximation; what changed is how
//! they are computed:
//! - every block product on split real/imaginary rows (the inner loop over a contiguous row, no branch), the inverse
//!   in place (Gauss–Jordan, row pivots by |.|², m³ instead of 2m³), the conjugate transposes formed once a node;
//! - the second order's estimate E = P₂(σ∘W) + (σ∘W)P₂† − W∘(u v† + v u†) with u = P₂v (σ = v v† is of rank one), two
//!   block products instead of the per-entry double loop;
//! - the per-run parts: one compare against the rule table's κ for "the nodes resolve this rate" (the same answer as
//!   `interp_points(κ) ≤ m`, the table being ascending), the Filon weights of a pair (b, a) the conjugates of (a, b)'s
//!   (exactly: j_l(−x) = (−1)^l j_l(x)), the phases from the states' (e^{iΔ_ab s} = e^{iRe λ_a s} e^{−iRe λ_b s}), the
//!   pairs that cancel in a flat list, the doubly fast products' bound summed without a list;
//! - the kick of the estimate by the block contraction the kick itself uses, and the kick of the sums not computed
//!   twice: the three booked parts leave here absolute and are made relative to the run's own kick after it
//!   (`Kernel::fd8_relative`).
//! Sizes: |.| as √(|.|²) (the bounds' maxima as max |.|² then one root). Results agree with part 7 to rounding
//! (`LIMS_FD8=2` runs both and records the largest differences, `FD8_CMP`).
use crate::limit_f16::Kernel;
use motion_core::C64;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// 0 off, 1 this implementation, 2 both (part 7's result kept, the differences recorded)
pub(crate) static FD8: AtomicU8 = AtomicU8::new(0);
thread_local! {
    /// `LIMS_FD8=2`: runs, largest |Δ sum|/max|sum|, largest |Δ booked|/booked (relative to part 7's)
    pub(crate) static FD8_CMP: std::cell::Cell<[f64; 3]> = const { std::cell::Cell::new([0.0; 3]) };
}

pub(crate) const FD8T_NAMES: [&str; 12] = ["setup, phases", "Filon weights", "cancel list, scratch", "node: blocks: setup, Nm', c_p", "node: weights", "node: dd factors, norm", "node: blocks (R, estimate, sums)", "estimate's kick", "dd bound", "sums written", "node: inverse (of the blocks' part)", "node: P.A, P2, T^-1, v (of the blocks' part)"];
/// The scratch a run keeps (no allocation once grown).
#[derive(Default)]
pub(crate) struct Fd8Scratch {
    leg_m: usize,
    /// P_l(t_i)(2l+1)w_i with the Filon sign of l (+, +, −, −, ...), [i][l]
    lsg: Vec<f64>,
    carrier: Vec<C64>,
    phase: Vec<C64>,
    sph: Vec<C64>,
    bes: Vec<f64>,
    cancel_at: Vec<u32>,
    cancel: Vec<u16>,
    s1: Vec<C64>,
    ds: Vec<C64>,
    fmax: Vec<[f64; 4]>,
    fprev: Vec<[C64; 2]>,
    /// the absolute booked parts of the last run (pair, doubly fast, norm) before `fd8_relative`
    pub abs: [f64; 3],
    pub kd: [f64; 3],
    pub pair_factor: f64,
}

/// C = A·B at a fixed size M (row-major, split): a row of C held in registers.
#[inline(always)]
fn mmul_k<const M: usize>(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64], cr: &mut [f64], ci: &mut [f64]) {
    let (ar, ai, br, bi) = (&ar[..M * M], &ai[..M * M], &br[..M * M], &bi[..M * M]);
    let (cr, ci) = (&mut cr[..M * M], &mut ci[..M * M]);
    for r in 0..M {
        let mut accr = [0.0f64; M];
        let mut acci = [0.0f64; M];
        for k in 0..M {
            let (xr, xi) = (ar[r * M + k], ai[r * M + k]);
            let brr: &[f64; M] = br[k * M..k * M + M].try_into().unwrap();
            let bri: &[f64; M] = bi[k * M..k * M + M].try_into().unwrap();
            for c in 0..M {
                accr[c] += xr * brr[c] - xi * bri[c];
                acci[c] += xr * bri[c] + xi * brr[c];
            }
        }
        cr[r * M..r * M + M].copy_from_slice(&accr);
        ci[r * M..r * M + M].copy_from_slice(&acci);
    }
}

/// C = A·B (m × m, row-major, split), dispatched to the fixed size
#[inline]
pub(crate) fn mmul(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64], m: usize, cr: &mut [f64], ci: &mut [f64]) {
    macro_rules! go {
        ($($k:literal)*) => {
            match m {
                $($k => return mmul_k::<$k>(ar, ai, br, bi, cr, ci),)*
                _ => {}
            }
        };
    }
    go!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
    mmul_any(ar, ai, br, bi, m, cr, ci)
}

/// C = A·B (m × m, row-major, split), any size
fn mmul_any(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64], m: usize, cr: &mut [f64], ci: &mut [f64]) {
    for r in 0..m {
        let (crr, cri) = (&mut cr[r * m..r * m + m], &mut ci[r * m..r * m + m]);
        crr.fill(0.0);
        cri.fill(0.0);
        for k in 0..m {
            let (xr, xi) = (ar[r * m + k], ai[r * m + k]);
            let (brr, bri) = (&br[k * m..k * m + m], &bi[k * m..k * m + m]);
            for c in 0..m {
                crr[c] += xr * brr[c] - xi * bri[c];
                cri[c] += xr * bri[c] + xi * brr[c];
            }
        }
    }
}

/// B = A† (conjugate transpose)
#[inline]
fn adj(ar: &[f64], ai: &[f64], m: usize, br: &mut [f64], bi: &mut [f64]) {
    for r in 0..m {
        for c in 0..m {
            br[c * m + r] = ar[r * m + c];
            bi[c * m + r] = -ai[r * m + c];
        }
    }
}

/// A ← A⁻¹ in place, dispatched to the fixed size.
fn inverse_in_place(ar: &mut [f64], ai: &mut [f64], m: usize) {
    macro_rules! go {
        ($($k:literal)*) => {
            match m {
                $($k => return inverse_k::<$k>(ar, ai),)*
                _ => {}
            }
        };
    }
    go!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
    inverse_any(ar, ai, m)
}

/// A ← A⁻¹ in place at a fixed size M (as `inverse_any`).
#[inline(always)]
fn inverse_k<const M: usize>(ar: &mut [f64], ai: &mut [f64]) {
    let (ar, ai) = (&mut ar[..M * M], &mut ai[..M * M]);
    let mut piv = [0usize; M];
    for k in 0..M {
        let mut p = k;
        let mut best = ar[k * M + k] * ar[k * M + k] + ai[k * M + k] * ai[k * M + k];
        for r in k + 1..M {
            let v = ar[r * M + k] * ar[r * M + k] + ai[r * M + k] * ai[r * M + k];
            if v > best {
                best = v;
                p = r;
            }
        }
        piv[k] = p;
        if p != k {
            for c in 0..M {
                ar.swap(p * M + c, k * M + c);
                ai.swap(p * M + c, k * M + c);
            }
        }
        let (dr, di) = (ar[k * M + k], ai[k * M + k]);
        let d2 = dr * dr + di * di;
        let (qr, qi) = (dr / d2, -di / d2);
        ar[k * M + k] = 1.0;
        ai[k * M + k] = 0.0;
        let mut rowr = [0.0f64; M];
        let mut rowi = [0.0f64; M];
        for c in 0..M {
            let (xr, xi) = (ar[k * M + c], ai[k * M + c]);
            rowr[c] = xr * qr - xi * qi;
            rowi[c] = xr * qi + xi * qr;
        }
        ar[k * M..k * M + M].copy_from_slice(&rowr);
        ai[k * M..k * M + M].copy_from_slice(&rowi);
        for r in 0..M {
            if r == k {
                continue;
            }
            let (fr, fi) = (ar[r * M + k], ai[r * M + k]);
            ar[r * M + k] = 0.0;
            ai[r * M + k] = 0.0;
            let xr: &mut [f64; M] = (&mut ar[r * M..r * M + M]).try_into().unwrap();
            let xi: &mut [f64; M] = (&mut ai[r * M..r * M + M]).try_into().unwrap();
            for c in 0..M {
                xr[c] -= fr * rowr[c] - fi * rowi[c];
                xi[c] -= fr * rowi[c] + fi * rowr[c];
            }
        }
    }
    for k in (0..M).rev() {
        let p = piv[k];
        if p != k {
            for r in 0..M {
                ar.swap(r * M + p, r * M + k);
                ai.swap(r * M + p, r * M + k);
            }
        }
    }
}

/// A ← A⁻¹ in place (Gauss–Jordan, row pivots by |.|², the column swaps undone at the end); m³ multiply-adds.
fn inverse_any(ar: &mut [f64], ai: &mut [f64], m: usize) {
    let mut piv = [0usize; 16];
    for k in 0..m {
        let mut p = k;
        let mut best = ar[k * m + k] * ar[k * m + k] + ai[k * m + k] * ai[k * m + k];
        for r in k + 1..m {
            let v = ar[r * m + k] * ar[r * m + k] + ai[r * m + k] * ai[r * m + k];
            if v > best {
                best = v;
                p = r;
            }
        }
        piv[k] = p;
        if p != k {
            for c in 0..m {
                ar.swap(p * m + c, k * m + c);
                ai.swap(p * m + c, k * m + c);
            }
        }
        // 1/a_kk
        let (dr, di) = (ar[k * m + k], ai[k * m + k]);
        let d2 = dr * dr + di * di;
        let (qr, qi) = (dr / d2, -di / d2);
        ar[k * m + k] = 1.0;
        ai[k * m + k] = 0.0;
        for c in 0..m {
            let (xr, xi) = (ar[k * m + c], ai[k * m + c]);
            ar[k * m + c] = xr * qr - xi * qi;
            ai[k * m + c] = xr * qi + xi * qr;
        }
        let mut rowr = [0.0f64; 16];
        let mut rowi = [0.0f64; 16];
        rowr[..m].copy_from_slice(&ar[k * m..k * m + m]);
        rowi[..m].copy_from_slice(&ai[k * m..k * m + m]);
        for r in 0..m {
            if r == k {
                continue;
            }
            let (fr, fi) = (ar[r * m + k], ai[r * m + k]);
            ar[r * m + k] = 0.0;
            ai[r * m + k] = 0.0;
            let (xr, xi) = (&mut ar[r * m..r * m + m], &mut ai[r * m..r * m + m]);
            for c in 0..m {
                xr[c] -= fr * rowr[c] - fi * rowi[c];
                xi[c] -= fr * rowi[c] + fi * rowr[c];
            }
        }
    }
    for k in (0..m).rev() {
        let p = piv[k];
        if p != k {
            for r in 0..m {
                ar.swap(r * m + p, r * m + k);
                ai.swap(r * m + p, r * m + k);
            }
        }
    }
}

impl Kernel {
    /// Part 7's `fdress` at its arithmetic (module documentation): fills `self.sums`, leaves the booked parts absolute in
    /// `self.fd8.abs` (made relative by `fd8_relative` once the kick is known). Returns nothing booked yet.
    pub(crate) fn fdress8(&mut self, inp: &crate::limit_f16::StepIn, gmax: &[f64; 16], use_pair: &[bool], rule: &motion_core::Rule) {
        let n = inp.n;
        let nn = n * n;
        let tau = inp.tau;
        let slots = inp.grads.len();
        let (perm, boff, bsz, poff, nb, np) = (self.lay.perm, self.lay.boff, self.lay.bsz, self.lay.poff, self.lay.nb, self.lay.np);
        let mg = self.fd.nrm.len();
        let m = self.points;
        let mut ops = 0.0f64;
        let mut sc = std::mem::take(&mut self.fd8);
        let ton = crate::limit_s_fdress::FDT_ON.load(Relaxed);
        let mut tacc = [0u64; 12];
        let mut tc = if ton { motion_core::kt::rdtsc() } else { 0 };
        macro_rules! sec {
            ($k:expr) => {
                if ton {
                    let t = motion_core::kt::rdtsc();
                    tacc[$k] += t.wrapping_sub(tc);
                    tc = t;
                }
            };
        }
        // the pairs: their states (blocks' order), Δ = Re(λ_a − λ_b), Nm = V†V, the mirror (b, a), 1/(iω), the
        // contraction bound
        let mut pa = [0usize; 256];
        let mut pb = [0usize; 256];
        let mut mir = [0usize; 256];
        let mut delta = [0.0f64; 256];
        let (mut nmr, mut nmi) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut iwr, mut iwi) = ([0.0f64; 256], [0.0f64; 256]);
        let mut wk = [0.0f64; 256];
        let lam_p: [C64; 16] = std::array::from_fn(|j| if j < n { self.lam[perm[j]] } else { C64::ZERO });
        for bi in 0..nb {
            let (so, mb, po) = (boff[bi], bsz[bi], poff[bi]);
            for r in 0..mb {
                for c in 0..mb {
                    let pi = po + r * mb + c;
                    pa[pi] = so + r;
                    pb[pi] = so + c;
                    mir[pi] = po + c * mb + r;
                    let (a, b) = (perm[so + r], perm[so + c]);
                    delta[pi] = (self.lam[a] - self.lam[b]).re;
                    let mut s = C64::ZERO;
                    for &q in &inp.blocks[bi] {
                        s = s.mul_add(self.v[q * n + a].conj(), self.v[q * n + b]);
                    }
                    nmr[pi] = s.re;
                    nmi[pi] = s.im;
                    if r != c {
                        // 1/(iω), ω = λ_r − λ_c
                        let om = lam_p[so + r] - lam_p[so + c];
                        let (xr, xi) = (-om.im, om.re);
                        let d2 = xr * xr + xi * xi;
                        iwr[pi] = xr / d2;
                        iwi[pi] = -xi / d2;
                    }
                    wk[pi] = gmax[bi] * self.colnorm[a] * self.colnorm[b];
                }
            }
        }
        ops += (np * 8) as f64;
        let resolved = &self.fd.resolved;
        // the rule's κ: a rate r is resolved by the m points iff ½|r|τ ≤ interp[min(m, len − 1)] (`interp_points`)
        let table = self.table.as_ref().unwrap().clone();
        let kmax = table.interp[m.min(table.interp.len() - 1)];
        let res_rate = |r: f64| 0.5 * r.abs() * tau <= kmax;
        // the phases: per state e^{iRe λ s_i}; per unresolved pair e^{iΔ s_i} = e_a e_b*
        sc.sph.clear();
        for i in 0..m {
            let s = self.fd.s[i];
            for j in 0..n {
                sc.sph.push(C64::cis(lam_p[j].re * s));
            }
        }
        ops += (n * m) as f64 * 4.0;
        sec!(0);
        // the Filon weights of each unresolved pair at the nodes: value_i -> shift·pw_i·e^{iΔ s_i}; (b, a) the conjugate
        if sc.leg_m != m {
            let leg = crate::limit_f16::legendre_rows(rule, m);
            sc.lsg.clear();
            for i in 0..m {
                for l in 0..m {
                    sc.lsg.push(leg[i * m + l] * if l % 4 < 2 { 1.0 } else { -1.0 });
                }
            }
            sc.leg_m = m;
        }
        sc.carrier.clear();
        sc.carrier.resize(np * m, C64::ZERO);
        sc.phase.clear();
        sc.phase.resize(np * m, C64::ZERO);
        let mut unres = [0u16; 256];
        let mut kidx = [0u16; 256];
        let mut nu = 0usize;
        for pi in 0..np {
            if resolved[pi] {
                continue;
            }
            unres[nu] = pi as u16;
            kidx[pi] = nu as u16;
            nu += 1;
            for i in 0..m {
                sc.phase[pi * m + i] = sc.sph[i * n + pa[pi]] * sc.sph[i * n + pb[pi]].conj();
            }
            if pa[pi] > pb[pi] && !resolved[mir[pi]] {
                continue;
            }
            let d = delta[pi];
            crate::limit_f16::spherical_bessels_pub(-d * tau * 0.5, m, &mut sc.bes);
            let shift = C64::cis(-d * tau * 0.5).scale(0.5 * tau);
            for i in 0..m {
                let row = &sc.lsg[i * m..i * m + m];
                let (mut sr, mut si) = (0.0f64, 0.0f64);
                let mut l = 0;
                while l + 1 < m {
                    sr += row[l] * sc.bes[l];
                    si += row[l + 1] * sc.bes[l + 1];
                    l += 2;
                }
                if l < m {
                    sr += row[l] * sc.bes[l];
                }
                sc.carrier[pi * m + i] = shift * C64::new(sr, si) * sc.phase[pi * m + i];
            }
            ops += (m * m) as f64 * 0.5 + (m * 2) as f64;
        }
        for k in 0..nu {
            let pi = unres[k] as usize;
            if pa[pi] > pb[pi] && !resolved[mir[pi]] {
                let q = mir[pi];
                for i in 0..m {
                    sc.carrier[pi * m + i] = sc.carrier[q * m + i].conj();
                }
            }
        }
        sec!(1);
        // per unresolved (a,b): the unresolved p whose sum with it is resolved (-> Gauss), a flat list
        sc.cancel_at.clear();
        sc.cancel.clear();
        sc.cancel_at.push(0);
        for k in 0..nu {
            let ab = unres[k] as usize;
            for &p in &unres[..nu] {
                if res_rate(delta[ab] + delta[p as usize]) {
                    sc.cancel.push(p);
                }
            }
            sc.cancel_at.push(sc.cancel.len() as u32);
        }
        sc.fmax.clear();
        sc.fmax.resize(np, [0.0; 4]);
        sc.fprev.clear();
        sc.fprev.resize(np, [C64::ZERO; 2]);
        let mut b_norm = 0.0f64;
        let mut hmax = 0.0f64;
        sc.s1.clear();
        sc.s1.resize(slots * np, C64::ZERO);
        sc.ds.clear();
        sc.ds.resize(slots * np, C64::ZERO);
        let (mut pmax2, mut p2max2) = (0.0f64, 0.0f64);
        let mut used = [false; 256];
        used[..np].copy_from_slice(&use_pair[..np]);
        let wk_used: [f64; 256] = std::array::from_fn(|pi| if pi < np && used[pi] { wk[pi] } else { 0.0 });
        let mut resv = [false; 256];
        resv[..np].copy_from_slice(&resolved[..np]);
        // the node's and the blocks' working matrices (each fully written where it is read)
        let (mut tir, mut tii) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut p2r, mut p2i) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut vr, mut vi) = ([0.0f64; 16], [0.0f64; 16]);
        let (mut cpr, mut cpi) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut ar, mut ai) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut pr, mut pim) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut qr, mut qi) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut t1r, mut t1i) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut kr, mut ki) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut xr, mut xi) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut bpr, mut bpi) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut ur, mut ui) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut yr, mut yi) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut hr_, mut hi_) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut wtr, mut wti) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut str_, mut sti) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut sgr, mut sgi) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut rr, mut ri) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut swr, mut swi) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut e1r, mut e1i) = ([0.0f64; 256], [0.0f64; 256]);
        let (mut e2r, mut e2i) = ([0.0f64; 256], [0.0f64; 256]);
        sec!(2);
        for i in 0..mg {
            let z = &self.fd.z[i * n..(i + 1) * n];
            let pd = &self.fd.pd[i * np..(i + 1) * np];
            let a_s = &self.fd.a_s[i * np..(i + 1) * np];
            let a_all = &self.fd.a_all[i * np..(i + 1) * np];
            let w = self.fd.w[i];
            let nx = self.fd.nrm[i];
            let h = &self.fd.h[i * slots..(i + 1) * slots];
            let hs: f64 = h.iter().map(|c| c.abs()).sum::<f64>();
            hmax = hmax.max(hs);
            // per block: T1⁻¹ = (1 − P)⁻¹, P₂ on the unresolved off-diagonal entries, T⁻¹ = T1⁻¹(1 + P₂),
            // v = (1 − P₂)(1 − P)z, σ = v v†; c_p = (T⁻†Nm T⁻¹)_{cr} σ_rc on the unresolved entries
            let (mut nfr, mut nfi) = (0.0f64, 0.0f64);
            for bi in 0..nb {
                let (so, mb, po) = (boff[bi], bsz[bi], poff[bi]);
                let mm = mb * mb;
                for e in 0..mm {
                    let p = pd[po + e];
                    pr[e] = p.re;
                    pim[e] = p.im;
                    pmax2 = pmax2.max(p.re * p.re + p.im * p.im);
                    qr[e] = a_all[po + e].re;
                    qi[e] = a_all[po + e].im;
                    ar[e] = -p.re;
                    ai[e] = -p.im;
                }
                for r in 0..mb {
                    ar[r * mb + r] += 1.0;
                }
                // v1 = (1 − P) z
                let (mut v1r, mut v1i) = ([0.0f64; 16], [0.0f64; 16]);
                for r in 0..mb {
                    let (mut sr, mut si) = (0.0, 0.0);
                    for c in 0..mb {
                        let (zr, zi) = (z[so + c].re, z[so + c].im);
                        sr += ar[r * mb + c] * zr - ai[r * mb + c] * zi;
                        si += ar[r * mb + c] * zi + ai[r * mb + c] * zr;
                    }
                    v1r[r] = sr;
                    v1i[r] = si;
                }
                t1r[..mm].copy_from_slice(&ar[..mm]);
                t1i[..mm].copy_from_slice(&ai[..mm]);
                sec!(3);
                inverse_in_place(&mut t1r[..mm], &mut t1i[..mm], mb);
                sec!(10);
                // PÂ, then K = Â_S|resolved − PÂ, P₂ = (K T1⁻¹)|unresolved off-diagonal ⊘ iω
                mmul(&pr[..mm], &pim[..mm], &qr[..mm], &qi[..mm], mb, &mut kr[..mm], &mut ki[..mm]);
                for e in 0..mm {
                    let (sr, si) = if resv[po + e] { (a_s[po + e].re, a_s[po + e].im) } else { (0.0, 0.0) };
                    kr[e] = sr - kr[e];
                    ki[e] = si - ki[e];
                }
                bpr[..mm].fill(0.0);
                bpi[..mm].fill(0.0);
                for r in 0..mb {
                    for c in 0..mb {
                        let e = r * mb + c;
                        let pi = po + e;
                        if r == c || resv[pi] {
                            continue;
                        }
                        // (K T1⁻¹)_rc
                        let (mut sr, mut si) = (0.0f64, 0.0f64);
                        for k in 0..mb {
                            let (a_r, a_i, b_r, b_i) = (kr[r * mb + k], ki[r * mb + k], t1r[k * mb + c], t1i[k * mb + c]);
                            sr += a_r * b_r - a_i * b_i;
                            si += a_r * b_i + a_i * b_r;
                        }
                        xr[e] = sr;
                        xi[e] = si;
                        let (er, ei) = (xr[e] * iwr[pi] - xi[e] * iwi[pi], xr[e] * iwi[pi] + xi[e] * iwr[pi]);
                        p2max2 = p2max2.max(er * er + ei * ei);
                        bpr[e] = er;
                        bpi[e] = ei;
                    }
                }
                // T⁻¹ = T1⁻¹ + T1⁻¹P₂
                mmul(&t1r[..mm], &t1i[..mm], &bpr[..mm], &bpi[..mm], mb, &mut ur[..mm], &mut ui[..mm]);
                for e in 0..mm {
                    tir[po + e] = t1r[e] + ur[e];
                    tii[po + e] = t1i[e] + ui[e];
                    p2r[po + e] = bpr[e];
                    p2i[po + e] = bpi[e];
                }
                // v = v1 − P₂v1
                for r in 0..mb {
                    let (mut sr, mut si) = (v1r[r], v1i[r]);
                    for c in 0..mb {
                        let (er, ei) = (bpr[r * mb + c], bpi[r * mb + c]);
                        sr -= er * v1r[c] - ei * v1i[c];
                        si -= er * v1i[c] + ei * v1r[c];
                    }
                    vr[so + r] = sr;
                    vi[so + r] = si;
                }
                sec!(11);
                // Q = T⁻†(Nm T⁻¹): c_rc = Q_cr σ_rc on the unresolved entries
                mmul(&nmr[po..po + mm], &nmi[po..po + mm], &tir[po..po + mm], &tii[po..po + mm], mb, &mut yr[..mm], &mut yi[..mm]);
                adj(&tir[po..po + mm], &tii[po..po + mm], mb, &mut hr_[..mm], &mut hi_[..mm]);
                mmul(&hr_[..mm], &hi_[..mm], &yr[..mm], &yi[..mm], mb, &mut qr[..mm], &mut qi[..mm]);
                for r in 0..mb {
                    for c in 0..mb {
                        let pi = po + r * mb + c;
                        if resv[pi] {
                            continue;
                        }
                        // σ_rc = v_r v_c*
                        let (sr, si) = (vr[so + r] * vr[so + c] + vi[so + r] * vi[so + c], vi[so + r] * vr[so + c] - vr[so + r] * vi[so + c]);
                        let (q_r, q_i) = (qr[c * mb + r], qi[c * mb + r]);
                        cpr[pi] = q_r * sr - q_i * si;
                        cpi[pi] = q_r * si + q_i * sr;
                        nfr += cpr[pi];
                        nfi += cpi[pi];
                    }
                }
                let _ = nfi;
                ops += (7 * mm * mb + 6 * mm) as f64;
            }
            sec!(3);
            // N_S = N − N_F
            let ns = nx - nfr;
            let ns2 = ns * ns;
            let mut phi = C64::ZERO;
            for &p in &unres[..nu] {
                let p = p as usize;
                phi = phi.mul_add(sc.carrier[p * m + i], C64::new(cpr[p], cpi[p]));
            }
            phi = phi.scale(-1.0 / ns2);
            // the weights W (for the estimate) and σ̃ = σ∘(W + the norm's first order)
            let wn = w / ns;
            for bi in 0..nb {
                let (so, mb, po) = (boff[bi], bsz[bi], poff[bi]);
                for r in 0..mb {
                    for c in 0..mb {
                        let pi = po + r * mb + c;
                        let (sr, si) = (vr[so + r] * vr[so + c] + vi[so + r] * vi[so + c], vi[so + r] * vr[so + c] - vr[so + r] * vi[so + c]);
                        sgr[pi] = sr;
                        sgi[pi] = si;
                        let (fr, fi) = if resv[pi] {
                            wtr[pi] = wn;
                            wti[pi] = 0.0;
                            (wn + phi.re, phi.im)
                        } else {
                            let cw = sc.carrier[pi * m + i].scale(1.0 / ns);
                            wtr[pi] = cw.re;
                            wti[pi] = cw.im;
                            let k = kidx[pi] as usize;
                            let (mut gr, mut gi) = (0.0f64, 0.0f64);
                            for &p in &sc.cancel[sc.cancel_at[k] as usize..sc.cancel_at[k + 1] as usize] {
                                gr += cpr[p as usize];
                                gi += cpi[p as usize];
                            }
                            let f = w / ns2;
                            (cw.re - gr * f, cw.im - gi * f)
                        };
                        str_[pi] = sr * fr - si * fi;
                        sti[pi] = sr * fi + si * fr;
                    }
                }
            }
            ops += (np * 3 + sc.cancel.len() + 2 * nu) as f64;
            sec!(4);
            // the doubly fast products' factors at this node: A_p = σ_p e^{iΔ_p s}/N_S, B_p = c_p e^{iΔ_p s}/N_S
            let mut nfa = 0.0f64;
            let ins = 1.0 / ns;
            for &p in &unres[..nu] {
                let p = p as usize;
                let ph = sc.phase[p * m + i].scale(ins);
                let fa = C64::new(sgr[p], sgi[p]) * ph;
                let fb = C64::new(cpr[p], cpi[p]) * ph;
                let f = &mut sc.fmax[p];
                f[0] = f[0].max(fa.re * fa.re + fa.im * fa.im);
                f[1] = f[1].max(fb.re * fb.re + fb.im * fb.im);
                if i > 0 {
                    let (da, db) = (fa - sc.fprev[p][0], fb - sc.fprev[p][1]);
                    f[2] += (da.re * da.re + da.im * da.im).sqrt();
                    f[3] += (db.re * db.re + db.im * db.im).sqrt();
                }
                sc.fprev[p] = [fa, fb];
                nfa += (cpr[p] * cpr[p] + cpi[p] * cpi[p]).sqrt();
            }
            nfa *= ins;
            // the norm's next order: |σ_ab| = |v_a||v_b|
            let mut vabs = [0.0f64; 16];
            for j in 0..n {
                vabs[j] = (vr[j] * vr[j] + vi[j] * vi[j]).sqrt();
            }
            let mut g = 0.0f64;
            for pi in 0..np {
                g += wk_used[pi] * vabs[pa[pi]] * vabs[pb[pi]];
            }
            let gabs = g * ins * hs;
            b_norm += w * gabs * nfa * nfa / (1.0 - nfa).max(1e-3);
            ops += (nu * 8 + np * 2 + n) as f64;
            sec!(5);
            // per block: R = T⁻¹σ̃T⁻†; the estimate E = P₂(σ∘W) + (σ∘W)P₂† − W∘(u v† + v u†), u = P₂v;
            // Ŝ_q += h_q R, Ŝ'_q += h_q E on the used pairs
            for bi in 0..nb {
                let (so, mb, po) = (boff[bi], bsz[bi], poff[bi]);
                let mm = mb * mb;
                mmul(&tir[po..po + mm], &tii[po..po + mm], &str_[po..po + mm], &sti[po..po + mm], mb, &mut xr[..mm], &mut xi[..mm]);
                adj(&tir[po..po + mm], &tii[po..po + mm], mb, &mut hr_[..mm], &mut hi_[..mm]);
                mmul(&xr[..mm], &xi[..mm], &hr_[..mm], &hi_[..mm], mb, &mut rr[..mm], &mut ri[..mm]);
                // σ∘W
                for e in 0..mm {
                    let pi = po + e;
                    swr[e] = sgr[pi] * wtr[pi] - sgi[pi] * wti[pi];
                    swi[e] = sgr[pi] * wti[pi] + sgi[pi] * wtr[pi];
                }
                mmul(&p2r[po..po + mm], &p2i[po..po + mm], &swr[..mm], &swi[..mm], mb, &mut e1r[..mm], &mut e1i[..mm]);
                adj(&p2r[po..po + mm], &p2i[po..po + mm], mb, &mut hr_[..mm], &mut hi_[..mm]);
                mmul(&swr[..mm], &swi[..mm], &hr_[..mm], &hi_[..mm], mb, &mut e2r[..mm], &mut e2i[..mm]);
                // u = P₂v
                let (mut ur, mut ui) = ([0.0f64; 16], [0.0f64; 16]);
                for r in 0..mb {
                    let (mut sr, mut si) = (0.0, 0.0);
                    for c in 0..mb {
                        let (er, ei) = (p2r[po + r * mb + c], p2i[po + r * mb + c]);
                        sr += er * vr[so + c] - ei * vi[so + c];
                        si += er * vi[so + c] + ei * vr[so + c];
                    }
                    ur[r] = sr;
                    ui[r] = si;
                }
                for r in 0..mb {
                    for c in 0..mb {
                        let e = r * mb + c;
                        let pi = po + e;
                        if !used[pi] {
                            continue;
                        }
                        // u_r v_c* + v_r u_c*
                        let (a_r, a_i) = (vr[so + c], -vi[so + c]);
                        let (b_r, b_i) = (ur[c], -ui[c]);
                        let qr = ur[r] * a_r - ui[r] * a_i + vr[so + r] * b_r - vi[so + r] * b_i;
                        let qi = ur[r] * a_i + ui[r] * a_r + vr[so + r] * b_i + vi[so + r] * b_r;
                        let er = e1r[e] + e2r[e] - (wtr[pi] * qr - wti[pi] * qi);
                        let ei = e1i[e] + e2i[e] - (wtr[pi] * qi + wti[pi] * qr);
                        let (s, ev) = (C64::new(rr[e], ri[e]), C64::new(er, ei));
                        for q in 0..slots {
                            sc.s1[q * np + pi] = sc.s1[q * np + pi].mul_add(h[q], s);
                            sc.ds[q * np + pi] = sc.ds[q * np + pi].mul_add(h[q], ev);
                        }
                    }
                }
                ops += (4 * mm * mb + 2 * slots * mm + 6 * mm) as f64;
            }
            sec!(6);
        }
        // the estimate's kick (the kick's own block contraction); the sums in the kernel's layout
        let kd = self.kick_of_pairs(inp, &sc.ds, slots, np);
        sec!(7);
        ops += (slots * (0..nb).map(|b| 2 * bsz[b] * bsz[b] * bsz[b] + 3 * bsz[b] * bsz[b]).sum::<usize>()) as f64;
        // the doubly fast products: one integration by parts on [0, τ] by the factors (|g(0)| + |g(τ)| + ∫|g'|)/|ω|
        let mut b_dd = 0.0f64;
        for k in 0..nu {
            let p = unres[k] as usize;
            sc.fmax[p][0] = sc.fmax[p][0].sqrt();
            sc.fmax[p][1] = sc.fmax[p][1].sqrt();
        }
        for k in 0..nu {
            let ab = unres[k] as usize;
            let fa = sc.fmax[ab];
            let (fa0, fa2) = (fa[0], fa[2]);
            let mut acc = 0.0f64;
            for &p in &unres[..nu] {
                let p = p as usize;
                let om = delta[ab] + delta[p];
                if res_rate(om) {
                    continue;
                }
                let fb = sc.fmax[p];
                let fb1 = fb[1];
                acc += (2.0 * fa0 * fb1 + fa0 * fb[3] + fb1 * fa2) / om.abs().max(1e-300);
            }
            b_dd += wk[ab] * hmax * acc;
        }
        ops += (nu * nu * 3) as f64;
        sec!(8);
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        for q in 0..slots {
            for pi in 0..np {
                let (a, b) = (perm[pa[pi]], perm[pb[pi]]);
                self.sums[q * nn + a * n + b] = sc.s1[q * np + pi];
            }
        }
        sec!(9);
        if ton {
            crate::limit_s_fdress::FDT.with(|c| {
                let mut a = c.get();
                for k in 0..12 {
                    a[k] += tacc[k];
                }
                c.set(a);
            });
            let mut cnt = [0.0f64; 12];
            cnt[0] = 1.0;
            cnt[1] = mg as f64;
            cnt[4] = nu as f64;
            cnt[5] = (nu * m * m) as f64;
            cnt[6] = sc.cancel.len() as f64;
            cnt[9] = slots as f64;
            cnt[10] = np as f64;
            cnt[11] = m as f64;
            for bi in 0..nb {
                cnt[2] += (mg * bsz[bi] * bsz[bi] * bsz[bi]) as f64;
                cnt[3] += (mg * bsz[bi] * bsz[bi]) as f64;
            }
            cnt[8] = (mg * use_pair.iter().filter(|&&u| u).count()) as f64;
            crate::limit_s_fdress::FDC.with(|c| {
                let mut a = c.get();
                for k in 0..12 {
                    a[k] += cnt[k];
                }
                c.set(a);
            });
        }
        let pmax = pmax2.sqrt();
        sc.pair_factor = 1.0 + 2.0 * pmax + p2max2.sqrt() / pmax.max(1e-300);
        sc.kd = kd;
        sc.abs = [kd.iter().map(|v| v * v).sum::<f64>().sqrt() * sc.pair_factor, b_dd, b_norm];
        self.fd.ops = ops;
        self.fd8 = sc;
    }

    /// The kick −Re Σ_q Σ_pq ∂G_q[p][q] (V Ŝ_q V†)[q][p] of per-pair sums (slot-major, the kernel's pair order), by blocks.
    pub(crate) fn kick_of_pairs(&self, inp: &crate::limit_f16::StepIn, sm: &[C64], slots: usize, np: usize) -> [f64; 3] {
        let n = inp.n;
        let (perm, bsz, poff, nb) = (self.lay.perm, self.lay.bsz, self.lay.poff, self.lay.nb);
        let boff = self.lay.boff;
        let mut k = [0.0f64; 3];
        for q in 0..slots {
            for bi in 0..nb {
                let (so, mb, po) = (boff[bi], bsz[bi], poff[bi]);
                let lab = &inp.blocks[bi];
                // T = V_b Ŝ (rows: the block's lab states), S_lab = T V_b†
                let mut t = [C64::ZERO; 256];
                for (x, &qq) in lab.iter().enumerate() {
                    for c in 0..mb {
                        let mut acc = C64::ZERO;
                        for r in 0..mb {
                            acc = acc.mul_add(self.v[qq * n + perm[so + r]], sm[q * np + po + r * mb + c]);
                        }
                        t[x * mb + c] = acc;
                    }
                }
                for (x, &qq) in lab.iter().enumerate() {
                    for (y, &pp) in lab.iter().enumerate() {
                        let mut acc = C64::ZERO;
                        for c in 0..mb {
                            acc = acc.mul_add(t[x * mb + c], self.v[pp * n + perm[so + c]].conj());
                        }
                        // S_lab[qq][pp]; kick −= Re ∂G[pp][qq]·S_lab[qq][pp]
                        for (ax, kv) in k.iter_mut().enumerate() {
                            let gm = inp.grads[q][ax];
                            *kv -= (gm[pp * n + qq] * acc).re;
                        }
                        let _ = y;
                    }
                }
            }
        }
        k
    }

    /// After the run's kick: the dressed quadrature's booked parts relative to it, added to `booked`.
    pub(crate) fn fd8_relative(&mut self) {
        let kn = self.kick.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        let a = self.fd8.abs;
        self.fd.b_pair = a[0] / kn;
        self.fd.b_dd = a[1] / kn;
        self.fd.b_norm = a[2] / kn;
        self.booked += (a[0] + a[1] + a[2]) / kn;
    }
}
