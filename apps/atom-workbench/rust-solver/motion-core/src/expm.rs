//! Exponentials (spec `10_core.md` §3.4–§3.5; owner of "指数作用", `20_ownership.md` §1).
//!
//! `expmv` by the Chebyshev (Jacobi–Anger) expansion: tA = −i(H + iK) + a scalar, H and K Hermitian, the scalar --
//! the middle of the spectral bounds -- taken out exactly; ρ ≥ ‖H‖₂ and γ ≥ ‖K‖₂, each the smaller of the Gershgorin
//! half width and the Frobenius norm off the diagonal mean; σ = max(ρ, γ). q = ⌈√(σγ)⌉ segments (q = 1 when
//! Hermitian), each a Clenshaw recurrence on X/σ with J_k generated alongside by Miller's backward recurrence; K the
//! least with 2(1 + √2)·Σ_{k>K} y^k/k! ≤ u, y = σr/2q, r = |w + √(w² − 1)|, w = (ρ + iγ)/σ (Crouzeix–Palencia's
//! (1 + √2) bound).
//!
//! `expm_eig`: with a decomposition at hand, e^{tA} = V·diag(e^{tλ})·W.

use crate::complex::C64;
use crate::dense::Mat;
use crate::eig::Eig;
use crate::work::Work;

/// e^{tA}·v (spec §3.4). Owner: "指数作用". Precondition: A square, v of its dimension, t finite. Guarantee: error ≤
/// u·‖v‖ times the segments q. Work: per segment K matrix-vector products (n² `COMPLEX` each) plus the bounds' n².
pub fn expmv(a: &Mat, t: f64, v: &[C64]) -> (Vec<C64>, Work) {
    todo!()
}

/// e^{tA} = V·diag(e^{tλ})·W from A's decomposition (spec §3.5). Precondition: `eig` is A's. Guarantee: within
/// n·u·κ₂ of the exact. Work: n `ELEMENTARY` + n³ `COMPLEX`.
pub fn expm_eig(eig: &Eig, t: f64) -> (Mat, Work) {
    todo!()
}
