//! LIMIT_S part 7 (`LIMS_FDRESS=1`, default off): the kick's sums by the dressed quadrature, every pair through one rule.
//!
//! The kick is ∫ h_q(s) ρ̂(s) ds per summed slot, ρ̂ = z z†/N in the eigen-basis (z = E∘y, N = ‖x‖²). A pair whose rate
//! the run's m points cannot resolve (the kernel's own interpolation rule, `RuleTable::interp_points`) turns fast; the
//! Filon pairs took its envelope as slow, but the couplings slave every fast component to the others (z_a ∋ P_ac z_c,
//! P the walk's first Magnus antiderivative) and the norm N carries the free fast pairs (N = Σ Nm_ba ρ_ab, Nm = V†V
//! non-diagonal): both put the resonant, slow part of one pair inside another pair's "envelope" at its rate, which the
//! nodes alias (LIMIT_S §44, §52).
//! Here, at each Gauss node:
//! 1. the slaving taken out to second order: v = T z, T = (1 − P₂)(1 − P), P on the unresolved coupling entries (the
//!    walk's P, exact for the quadratic couplings), P₂ = [(Â_S − PÂ)(1 − P)⁻¹]_U ⊘ iω its leading second-order term;
//!    ρ = T⁻¹ σ T⁻†, σ = v v†, exactly (no truncation in going back);
//! 2. each σ entry by its own rule: resolved -> the Gauss weight; unresolved -> the Filon weight at its own rate (the
//!    envelope σ_ab e^{iΔs} clean to third order);
//! 3. the norm: N = N_S + N_F (σ's resolved and unresolved entries with Nm' = T⁻†Nm T⁻¹); 1/N = 1/N_S − N_F/N_S² + ...:
//!    the products σ_ab σ_p (p unresolved) by the product's rate: (a,b) resolved -> p's Filon weight; (a,b)
//!    unresolved and the sum resolved -> Gauss; both unresolved and the sum not ("doubly fast") left out and booked;
//! 4. Ŝ_q += h_q T⁻¹ σ̃ T⁻†.
//! Booked (relative to the kick): the same quadrature with the first-order slaving against the second (the embedded
//! pair: |K₁ − K₂|), the doubly fast products by one integration by parts on the nodes ((2 max|g| + Σ|Δg|)/|ω|), and
//! the norm's next order (Σ w g_abs n_F²/(1 − n_F)).
use crate::limit_f16::Kernel;
use motion_core::C64;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

pub(crate) static FDRESS: AtomicBool = AtomicBool::new(false);
/// LIMIT_S part 8 (diagnostic, with `LIMS_KT16=1`): the dressed quadrature's sections in TSC cycles, and its counts.
pub(crate) static FDT_ON: AtomicBool = AtomicBool::new(false);
pub(crate) const FDT_NAMES: [&str; 12] = ["setup", "Filon weights", "cancel/dd lists", "node: inverse", "node: P.A + P2", "node: Tinv, v, sigma", "node: Nm', c_p", "node: weights", "node: dd factors, norm", "node: Tinv s Tinv^H, estimate", "kick_of x2", "dd bound, sums"];
thread_local! {
    pub(crate) static FDT: std::cell::Cell<[u64; 12]> = const { std::cell::Cell::new([0; 12]) };
    /// runs, nodes, Σ_node Σ_b mb³, Σ_node Σ_b mb², Σ_run unres, Σ_run unres·m², Σ_run Σ|cancel|, Σ_run |dd|,
    /// Σ_node used pairs, Σ_run slots, Σ_run np, Σ_run m
    pub(crate) static FDC: std::cell::Cell<[f64; 12]> = const { std::cell::Cell::new([0.0; 12]) };
}

/// a ← a·b (m × m, row-major)
fn mul(a: &[C64], b: &[C64], m: usize, out: &mut [C64]) {
    for r in 0..m {
        for c in 0..m {
            let mut s = C64::ZERO;
            for k in 0..m {
                s = s.mul_add(a[r * m + k], b[k * m + c]);
            }
            out[r * m + c] = s;
        }
    }
}

/// The inverse of an m × m complex matrix by Gauss–Jordan with partial pivoting.
fn inverse(a: &[C64], m: usize, out: &mut [C64]) {
    let mut w = [C64::ZERO; 512];
    for r in 0..m {
        for c in 0..m {
            w[r * 2 * m + c] = a[r * m + c];
            w[r * 2 * m + m + c] = if r == c { C64::ONE } else { C64::ZERO };
        }
    }
    let wd = 2 * m;
    for col in 0..m {
        let mut piv = col;
        for r in col + 1..m {
            if w[r * wd + col].abs() > w[piv * wd + col].abs() {
                piv = r;
            }
        }
        if piv != col {
            for c in 0..wd {
                w.swap(piv * wd + c, col * wd + c);
            }
        }
        let inv = C64::ONE / w[col * wd + col];
        for c in 0..wd {
            w[col * wd + c] = w[col * wd + c] * inv;
        }
        for r in 0..m {
            if r != col {
                let f = w[r * wd + col];
                if f != C64::ZERO {
                    for c in 0..wd {
                        let t = w[col * wd + c];
                        w[r * wd + c] -= f * t;
                    }
                }
            }
        }
    }
    for r in 0..m {
        for c in 0..m {
            out[r * m + c] = w[r * wd + m + c];
        }
    }
}

/// What the walk stores at each Gauss node for the dressed quadrature (pairs in the kernel's pair order, states in the
/// blocks' order `lay.perm`).
#[derive(Default)]
pub(crate) struct FdStore {
    /// per node: z (n), then the dressed P, Â without the dressed entries, the whole Â (np each)
    pub z: Vec<C64>,
    pub pd: Vec<C64>,
    pub a_s: Vec<C64>,
    pub a_all: Vec<C64>,
    /// per node: ‖x‖², s, the Gauss weight; per node and summed slot h_q(s)
    pub nrm: Vec<f64>,
    pub s: Vec<f64>,
    pub w: Vec<f64>,
    pub h: Vec<C64>,
    /// per (coupling slot, pair): the entry dressed (its micromotion not resolved by the nodes)
    pub dressed: Vec<bool>,
    /// per pair: its own rate resolved by the nodes
    pub resolved: Vec<bool>,
    /// the last run's booked parts (relative to the kick): the embedded pair, the doubly fast products, the norm's
    /// next order; the operations (complex multiply-adds) for the counted work
    pub b_pair: f64,
    pub b_dd: f64,
    pub b_norm: f64,
    pub ops: f64,
}

impl Kernel {
    /// Fill `self.sums` by the dressed quadrature from `self.fd` (module documentation); returns the booked part.
    /// `gmax`: per block the largest |∂G| entry (the pairs' contraction bound with `colnorm`); `use_pair`: the pairs the
    /// kick takes (kept or Filon; the dropped ones stay booked by the pair rule).
    pub(crate) fn fdress(&mut self, inp: &crate::limit_f16::StepIn, gmax: &[f64; 16], use_pair: &[bool], rule: &motion_core::Rule) -> f64 {
        let n = inp.n;
        let nn = n * n;
        let tau = inp.tau;
        let slots = inp.grads.len();
        let lay = &self.lay;
        let (perm, boff, bsz, poff, nb, np) = (lay.perm, lay.boff, lay.bsz, lay.poff, lay.nb, lay.np);
        let mg = self.fd.nrm.len();
        let m = self.points;
        debug_assert_eq!(mg, m);
        let mut ops = 0.0f64;
        let ton = FDT_ON.load(Relaxed);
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
        let mut cnt = [0.0f64; 12];
        // the pairs: their states (blocks' order), Δ = Re(λ_a − λ_b), Nm = V†V
        let mut pa = [0usize; 256];
        let mut pb = [0usize; 256];
        let mut pblk = [0usize; 256];
        let mut delta = [0.0f64; 256];
        let mut nm = [C64::ZERO; 256];
        for bi in 0..nb {
            let (so, mb, po) = (boff[bi], bsz[bi], poff[bi]);
            for r in 0..mb {
                for c in 0..mb {
                    let pi = po + r * mb + c;
                    pa[pi] = so + r;
                    pb[pi] = so + c;
                    pblk[pi] = bi;
                    let (a, b) = (perm[so + r], perm[so + c]);
                    delta[pi] = (self.lam[a] - self.lam[b]).re;
                    let mut s = C64::ZERO;
                    for &q in &inp.blocks[bi] {
                        s = s.mul_add(self.v[q * n + a].conj(), self.v[q * n + b]);
                    }
                    nm[pi] = s;
                }
            }
        }
        sec!(0);
        let resolved = &self.fd.resolved;
        // the Filon weights of each unresolved pair at the nodes: value_i -> shift·pw_i·e^{iΔ s_i} (the kernel's Filon)
        let leg = crate::limit_f16::legendre_rows(rule, m);
        let mut carrier = vec![C64::ZERO; np * m];
        let mut phase = vec![C64::ZERO; np * m];
        let mut bes = Vec::new();
        for pi in 0..np {
            if resolved[pi] {
                continue;
            }
            let d = delta[pi];
            crate::limit_f16::spherical_bessels_pub(-d * tau * 0.5, m, &mut bes);
            let shift = C64::cis(-d * tau * 0.5).scale(0.5 * tau);
            for i in 0..m {
                let (mut sr, mut si) = (0.0f64, 0.0f64);
                for l in 0..m {
                    let sg = if l % 4 < 2 { 1.0 } else { -1.0 };
                    if l % 2 == 0 {
                        sr += leg[i * m + l] * sg * bes[l];
                    } else {
                        si += leg[i * m + l] * sg * bes[l];
                    }
                }
                let ph = C64::cis(d * self.fd.s[i]);
                phase[pi * m + i] = ph;
                carrier[pi * m + i] = shift * C64::new(sr, si) * ph;
            }
            ops += (m * m) as f64;
        }
        sec!(1);
        let unres: Vec<usize> = (0..np).filter(|&pi| !resolved[pi]).collect();
        // per unresolved (a,b): the unresolved p whose sum with it is resolved (-> Gauss); the doubly fast rest (booked)
        let table = self.table.as_ref().unwrap().clone();
        let res_rate = |r: f64| {
            let p = table.interp_points(0.5 * r.abs() * tau);
            p < table.interp.len() && p <= m
        };
        let mut cancel: Vec<Vec<usize>> = vec![Vec::new(); np];
        let mut dd: Vec<(usize, usize, f64)> = Vec::new();
        for &ab in &unres {
            for &p in &unres {
                let om = delta[ab] + delta[p];
                if res_rate(om) {
                    cancel[ab].push(p);
                } else {
                    dd.push((ab, p, om));
                }
            }
        }
        let wk = |pi: usize| gmax[pblk[pi]] * self.colnorm[perm[pa[pi]]] * self.colnorm[perm[pb[pi]]];
        let mut fmax = vec![[0.0f64; 4]; np];
        let mut fprev = vec![[C64::ZERO; 2]; np];
        let mut sa = vec![0.0f64; np];
        let mut ca = vec![0.0f64; np];
        let mut b_norm = 0.0f64;
        let mut hmax = 0.0f64;
        // the sums (first-order slaving) and the second order's leading change of them (the estimate)
        let mut s1 = vec![C64::ZERO; slots * np];
        let mut ds = vec![C64::ZERO; slots * np];
        let (mut pmax, mut p2max) = (0.0f64, 0.0f64);
        let lam_p: Vec<C64> = (0..n).map(|j| self.lam[perm[j]]).collect();
        if ton {
            cnt[0] = 1.0;
            cnt[1] = mg as f64;
            cnt[4] = unres.len() as f64;
            cnt[5] = (unres.len() * m * m) as f64;
            cnt[6] = cancel.iter().map(|c| c.len()).sum::<usize>() as f64;
            cnt[7] = dd.len() as f64;
            cnt[9] = slots as f64;
            cnt[10] = np as f64;
            cnt[11] = m as f64;
            for bi in 0..nb {
                cnt[2] += (mg * bsz[bi] * bsz[bi] * bsz[bi]) as f64;
                cnt[3] += (mg * bsz[bi] * bsz[bi]) as f64;
            }
            cnt[8] = (mg * use_pair.iter().filter(|&&u| u).count()) as f64;
        }
        sec!(2);
        for i in 0..mg {
            let z = &self.fd.z[i * n..(i + 1) * n];
            let pd = &self.fd.pd[i * np..(i + 1) * np];
            let a_s = &self.fd.a_s[i * np..(i + 1) * np];
            let a_all = &self.fd.a_all[i * np..(i + 1) * np];
            let w = self.fd.w[i];
            let nx = self.fd.nrm[i];
            let h = &self.fd.h[i * slots..(i + 1) * slots];
            hmax = hmax.max(h.iter().map(|c| c.abs()).sum::<f64>());
            // per block: T = 1 − P and T⁻¹; v = T z, σ = v v†; Nm' = T⁻†Nm T⁻¹ on the unresolved entries;
            // P₂ = [(Â_S − PÂ)(1 − P)⁻¹]_U ⊘ iω with (1 − P)⁻¹ ≈ 1 + P (for the estimate only)
            let mut ti = [C64::ZERO; 256];
            let mut sig = [C64::ZERO; 256];
            let mut p2 = [C64::ZERO; 256];
            let mut cp = [C64::ZERO; 256];
            let mut nf = C64::ZERO;
            for bi in 0..nb {
                let (so, mb, po) = (boff[bi], bsz[bi], poff[bi]);
                let mm = mb * mb;
                let mut a = [C64::ZERO; 256];
                for r in 0..mb {
                    for c in 0..mb {
                        let e = pd[po + r * mb + c];
                        pmax = pmax.max(e.abs());
                        a[r * mb + c] = if r == c { C64::ONE } else { C64::ZERO } - e;
                    }
                }
                let mut t1i = [C64::ZERO; 256];
                inverse(&a[..mm], mb, &mut t1i[..mm]);
                sec!(3);
                let mut pa_ = [C64::ZERO; 256];
                mul(&pd[po..po + mm], &a_all[po..po + mm], mb, &mut pa_[..mm]);
                // P₂ on the unresolved (r, c): K_rc = Σ_k kx_rk T1⁻¹_kc, kx = Â_S − PÂ (Â_S only where it is slow: on a
                // pair the nodes resolve; on an unresolved pair a coupling left undressed is resonant dynamics)
                let mut ip2 = [C64::ZERO; 256];
                for r in 0..mb {
                    ip2[r * mb + r] = C64::ONE;
                    for c in 0..mb {
                        let pi = po + r * mb + c;
                        if resolved[pi] || r == c {
                            continue;
                        }
                        let mut kv = C64::ZERO;
                        for k in 0..mb {
                            let ak = if resolved[po + r * mb + k] { a_s[po + r * mb + k] } else { C64::ZERO };
                            kv = kv.mul_add(ak - pa_[r * mb + k], t1i[k * mb + c]);
                        }
                        let om = lam_p[so + r] - lam_p[so + c];
                        let e = kv / C64::new(-om.im, om.re);
                        p2max = p2max.max(e.abs());
                        p2[pi] = e;
                        ip2[r * mb + c] = e;
                    }
                }
                sec!(4);
                // T⁻¹ = T1⁻¹(1 + P₂); v = (1 − P₂)(T1 z)
                mul(&t1i[..mm], &ip2[..mm], mb, &mut ti[po..po + mm]);
                let mut v1 = [C64::ZERO; 16];
                for r in 0..mb {
                    let mut s = C64::ZERO;
                    for c in 0..mb {
                        s = s.mul_add(a[r * mb + c], z[so + c]);
                    }
                    v1[r] = s;
                }
                let mut v = [C64::ZERO; 16];
                for r in 0..mb {
                    let mut s = v1[r];
                    for c in 0..mb {
                        let e = p2[po + r * mb + c];
                        if e != C64::ZERO {
                            s -= e * v1[c];
                        }
                    }
                    v[r] = s;
                }
                for r in 0..mb {
                    for c in 0..mb {
                        sig[po + r * mb + c] = v[r] * v[c].conj();
                    }
                }
                sec!(5);
                let mut y = [C64::ZERO; 256];
                mul(&nm[po..po + mm], &ti[po..po + mm], mb, &mut y[..mm]);
                for r in 0..mb {
                    for c in 0..mb {
                        let pi = po + r * mb + c;
                        if resolved[pi] {
                            continue;
                        }
                        // c_p = Nm'_{cr} σ_rc, Nm'_{cr} = Σ_k conj(T⁻¹_{kc}) (Nm T⁻¹)_{kr}
                        let mut s = C64::ZERO;
                        for k in 0..mb {
                            s = s.mul_add(ti[po + k * mb + c].conj(), y[k * mb + r]);
                        }
                        cp[pi] = s * sig[pi];
                        nf += cp[pi];
                    }
                }
                ops += (6 * mm * mb + 4 * mm) as f64;
                sec!(6);
            }
            // N_S = N − N_F (tr(Nm'σ) = ‖x‖² for this T, to O(P₂²))
            let ns = nx - nf.re;
            let ns2 = ns * ns;
            let mut phi = C64::ZERO;
            for &p in &unres {
                phi = phi.mul_add(carrier[p * m + i], cp[p]);
            }
            phi = phi.scale(-1.0 / ns2);
            // the weighted σ̃ and the primary weights W (for the estimate)
            let mut st = [C64::ZERO; 256];
            let mut wt = [C64::ZERO; 256];
            for pi in 0..np {
                if resolved[pi] {
                    wt[pi] = C64::real(w / ns);
                    st[pi] = sig[pi] * (wt[pi] + phi);
                } else {
                    wt[pi] = carrier[pi * m + i].scale(1.0 / ns);
                    let mut g = C64::ZERO;
                    for &p in &cancel[pi] {
                        g += cp[p];
                    }
                    st[pi] = sig[pi] * (wt[pi] - g.scale(w / ns2));
                }
            }
            ops += (np * 3 + unres.len() * (unres.len() + 2)) as f64;
            sec!(7);
            // the doubly fast products' factors at this node: A_p = σ_p e^{iΔ_p s}/N_S, B_p = c_p e^{iΔ_p s}/N_S, their
            // largest size and variation over the nodes (g = A_ab B_p: max|g| ≤ maxA maxB, TV(g) ≤ maxA TV(B) + maxB TV(A))
            for &p in &unres {
                let fa = sig[p] * phase[p * m + i].scale(1.0 / ns);
                let fb = cp[p] * phase[p * m + i].scale(1.0 / ns);
                sa[p] = sig[p].abs();
                ca[p] = cp[p].abs();
                fmax[p][0] = fmax[p][0].max(fa.abs());
                fmax[p][1] = fmax[p][1].max(fb.abs());
                if i > 0 {
                    fmax[p][2] += (fa - fprev[p][0]).abs();
                    fmax[p][3] += (fb - fprev[p][1]).abs();
                }
                fprev[p] = [fa, fb];
            }
            // the norm's next order
            let nfa: f64 = unres.iter().map(|&p| ca[p]).sum::<f64>() / ns;
            let gabs: f64 = (0..np).filter(|&pi| use_pair[pi]).map(|pi| wk(pi) * sig[pi].abs()).sum::<f64>() / ns * h.iter().map(|c| c.abs()).sum::<f64>();
            b_norm += w * gabs * nfa * nfa / (1.0 - nfa).max(1e-3);
            ops += (unres.len() * 8 + np * 2) as f64;
            sec!(8);
            // r = T⁻¹ σ̃ T⁻† per block -> Ŝ_q += h_q r; the estimate: E = P₂(Wσ) − W(P₂σ) and its mirror, Ŝ'_q += h_q E
            for bi in 0..nb {
                let (mb, po) = (bsz[bi], poff[bi]);
                let mm = mb * mb;
                let mut x = [C64::ZERO; 256];
                mul(&ti[po..po + mm], &st[po..po + mm], mb, &mut x[..mm]);
                for r in 0..mb {
                    for c in 0..mb {
                        let pi = po + r * mb + c;
                        if !use_pair[pi] {
                            continue;
                        }
                        let mut s = C64::ZERO;
                        for k in 0..mb {
                            s = s.mul_add(x[r * mb + k], ti[po + c * mb + k].conj());
                        }
                        let mut e = C64::ZERO;
                        for k in 0..mb {
                            let (pk, qk) = (po + r * mb + k, po + k * mb + c);
                            if p2[pk] != C64::ZERO {
                                e += p2[pk] * sig[qk] * (wt[qk] - wt[pi]);
                            }
                            let (pk2, qk2) = (po + c * mb + k, po + r * mb + k);
                            if p2[pk2] != C64::ZERO {
                                e += sig[qk2] * p2[pk2].conj() * (wt[qk2] - wt[pi]);
                            }
                        }
                        for q in 0..slots {
                            s1[q * np + pi] = s1[q * np + pi].mul_add(h[q], s);
                            ds[q * np + pi] = ds[q * np + pi].mul_add(h[q], e);
                        }
                    }
                }
                ops += (2 * mm * mb + 2 * slots * mm + 2 * mm * mb) as f64;
            }
            sec!(9);
        }
        // the sums in the kernel's layout (eigen-basis indices)
        let kick_of = |sm: &[C64]| -> [f64; 3] {
            // S_lab = V Ŝ V† per slot, kick_i = −Σ Re ∂G_i[p][q]·S_lab[q][p]
            let mut k = [0.0f64; 3];
            for q in 0..slots {
                let mut lab = vec![C64::ZERO; nn];
                for pi in 0..np {
                    let (a, b) = (perm[pa[pi]], perm[pb[pi]]);
                    let sv = sm[q * np + pi];
                    if sv == C64::ZERO {
                        continue;
                    }
                    for &qq in &inp.blocks[pblk[pi]] {
                        let t = self.v[qq * n + a] * sv;
                        for &pp in &inp.blocks[pblk[pi]] {
                            lab[qq * n + pp] = lab[qq * n + pp].mul_add(t, self.v[pp * n + b].conj());
                        }
                    }
                }
                for (ax, kv) in k.iter_mut().enumerate() {
                    let gm = inp.grads[q][ax];
                    let mut f = 0.0;
                    for p in 0..n {
                        for qq in 0..n {
                            f += (gm[p * n + qq] * lab[qq * n + p]).re;
                        }
                    }
                    *kv -= f;
                }
            }
            k
        };
        let k1 = kick_of(&s1);
        let kd = kick_of(&ds);
        let kn = k1.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        // the second-order slaving's change of the kick (its leading term, T⁻¹ taken as 1): the embedded estimate of the
        // result's slaving error (the first order's error; the result has the second), with the margins of what the
        // linearization leaves out (T⁻¹ − 1 ~ P, the next order ~ P₂/P)
        let b_pair = kd.iter().map(|v| v * v).sum::<f64>().sqrt() / kn * (1.0 + 2.0 * pmax + p2max / pmax.max(1e-300));
        sec!(10);
        let mut b_dd = 0.0f64;
        // one integration by parts on [0, τ]: |∫g e^{−iωs}| ≤ (|g(0)| + |g(τ)| + ∫|g'|)/|ω|, on the nodes by the factors
        for &(ab, p, om) in &dd {
            let (fa, fb) = (fmax[ab], fmax[p]);
            b_dd += wk(ab) * hmax * (2.0 * fa[0] * fb[1] + fa[0] * fb[3] + fb[1] * fa[2]) / om.abs().max(1e-300);
        }
        ops += (dd.len() * 3) as f64;
        b_dd /= kn;
        let b_norm = b_norm / kn;
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        for q in 0..slots {
            for pi in 0..np {
                let (a, b) = (perm[pa[pi]], perm[pb[pi]]);
                self.sums[q * nn + a * n + b] = s1[q * np + pi];
            }
        }
        ops += (2 * slots * np * 16) as f64;
        sec!(11);
        if ton {
            FDT.with(|c| {
                let mut a = c.get();
                for k in 0..12 {
                    a[k] += tacc[k];
                }
                c.set(a);
            });
            FDC.with(|c| {
                let mut a = c.get();
                for k in 0..12 {
                    a[k] += cnt[k];
                }
                c.set(a);
            });
        }
        self.fd.b_pair = b_pair;
        self.fd.b_dd = b_dd;
        self.fd.b_norm = b_norm;
        self.fd.ops = ops;
        b_pair + b_dd + b_norm
    }
}
