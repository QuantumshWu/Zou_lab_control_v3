//! Small dense helpers of the fold: matrices built element by element, the resolvent from a spectrum. Nothing here is
//! a quantity of the solver's; the products and decompositions are `motion_core`'s.

use motion_core::{eig, eig_no_kappa, kappa2_up, Eig, EigError, Mat, Work, C64, COMPLEX, DIVISION, MOVED};

/// The rows × cols matrix of `f(i, j)`. Work: none counted (set-up).
pub(crate) fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> C64) -> Mat {
    let mut data = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            data.push(f(i, j));
        }
    }
    Mat { rows, cols, data }
}

/// The rows × cols zero matrix. Work: none counted (set-up; callers count `MOVED` where it matters).
pub(crate) fn zeros(rows: usize, cols: usize) -> Mat {
    Mat { rows, cols, data: vec![C64::ZERO; rows * cols] }
}

/// The submatrix of rows `rows` and columns `cols` (indices into m). Work: `MOVED` per element.
pub(crate) fn sub(m: &Mat, rows: &[usize], cols: &[usize]) -> (Mat, Work) {
    let out = from_fn(rows.len(), cols.len(), |i, j| m[(rows[i], cols[j])]);
    let w = Work(MOVED * (rows.len() * cols.len()) as f64);
    (out, w)
}

/// Whether a matrix has an element other than an exact zero.
pub(crate) fn nonzero(m: &Mat) -> bool {
    m.data.iter().any(|z| *z != C64::ZERO)
}

/// |m| elementwise, as reals, row-major.
pub(crate) fn moduli(m: &Mat) -> Vec<f64> {
    m.data.iter().map(|z| z.re.hypot(z.im)).collect()
}

/// x·ρ where x is not an exact zero, else zero: the resolvent applied to a vector reaches only the components of the
/// generator's graph the vector touches (V and W are block-diagonal with exact zeros, `Spectrum::of`), so a
/// component it does not touch contributes nothing even where its own eigenvalue sits at z (ρ infinite there -- a
/// ground state at its own energy when a static or at-rest component is folded).
pub(crate) fn times(x: C64, rho: C64) -> C64 {
    if x == C64::ZERO { C64::ZERO } else { x * rho }
}

/// A block's spectrum for resolvents at many z: G = V·diag(λ)·W, R(z)^{J+1} = V·diag((z − λ)^{−(J+1)})·W.
#[derive(Clone, Debug)]
pub(crate) struct Spectrum {
    pub eig: Eig,
}

impl Spectrum {
    /// The spectrum of the d × d block generator G, decomposed per connected component of its graph (the
    /// off-diagonal exact nonzeros): V and W block-diagonal with exact zeros between components, so the resolvent keeps
    /// the generator's block structure exactly (`motion_core::eig` per component). κ₂ the strict upper bound of the
    /// whole V's ‖V‖₂‖V⁻¹‖₂ (`motion_core::kappa2_up`, every rounding counted; `12_structure_fold.md` §5.4).
    /// Work: the components' `eig`s and κ₂'s bound.
    pub(crate) fn of(g: &Mat) -> Result<(Spectrum, Work), EigError> {
        let d = g.rows;
        let local: Vec<usize> = (0..d).collect();
        let parts = super::plan::components(&local, &|i, j| i != j && g[(i, j)] != C64::ZERO);
        let mut work = Work((d * d) as f64);
        if parts.len() == 1 {
            let (e, w) = eig(g)?;
            return Ok((Spectrum { eig: e }, work + w));
        }
        let mut values = vec![C64::ZERO; d];
        let mut cond = vec![0.0; d];
        let mut right = zeros(d, d);
        let mut left = zeros(d, d);
        for part in &parts {
            let (b, w) = sub(g, part, part);
            work += w;
            let (e, w) = eig(&b)?;
            work += w;
            // Eigenvalue k of the part takes the slot of its k-th state.
            for (k, &sk) in part.iter().enumerate() {
                values[sk] = e.values[k];
                cond[sk] = e.cond[k];
                for (i, &si) in part.iter().enumerate() {
                    right[(si, sk)] = e.right[(i, k)];
                    left[(sk, si)] = e.left[(k, i)];
                }
            }
        }
        let (kappa2, w) = kappa2_up(&right, &left);
        work += w;
        Ok((Spectrum { eig: Eig { values, right, left, cond, kappa2 } }, work))
    }

    /// `of` without κ₂ (`motion_core::eig_no_kappa`), for the readers of λ, V and W alone (the point fold N3, the
    /// draft's gap at s = 1); `kappa2` is left 0. Work: the components' decompositions.
    pub(crate) fn of_no_kappa(g: &Mat) -> Result<(Spectrum, Work), EigError> {
        let d = g.rows;
        let local: Vec<usize> = (0..d).collect();
        let parts = super::plan::components(&local, &|i, j| i != j && g[(i, j)] != C64::ZERO);
        let mut work = Work((d * d) as f64);
        if parts.len() == 1 {
            let (e, w) = eig_no_kappa(g)?;
            return Ok((Spectrum { eig: e }, work + w));
        }
        let mut values = vec![C64::ZERO; d];
        let mut cond = vec![0.0; d];
        let mut right = zeros(d, d);
        let mut left = zeros(d, d);
        for part in &parts {
            let (b, w) = sub(g, part, part);
            work += w;
            let (e, w) = eig_no_kappa(&b)?;
            work += w;
            for (k, &sk) in part.iter().enumerate() {
                values[sk] = e.values[k];
                cond[sk] = e.cond[k];
                for (i, &si) in part.iter().enumerate() {
                    right[(si, sk)] = e.right[(i, k)];
                    left[(sk, si)] = e.left[(k, i)];
                }
            }
        }
        Ok((Spectrum { eig: Eig { values, right, left, cond, kappa2: 0.0 } }, work))
    }

    /// ρ_i = 1/(z − λ_i) per eigenvalue: the resolvent's eigenvalues at z. Work: `DIVISION` + 2·`COMPLEX` each.
    pub(crate) fn rho(&self, z: C64) -> (Vec<C64>, Work) {
        let r: Vec<C64> = self.eig.values.iter().map(|&l| C64::ONE / (z - l)).collect();
        let w = Work((DIVISION + 2.0 * COMPLEX) * r.len() as f64);
        (r, w)
    }
}
