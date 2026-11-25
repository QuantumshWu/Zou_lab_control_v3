//! Small dense helpers of the fold: matrices built element by element, the resolvent from a spectrum. Nothing here is
//! a quantity of the solver's; the products and decompositions are `motion_core`'s.

use motion_core::{eig, Eig, EigError, Mat, Work, C64, COMPLEX, DIVISION, MOVED};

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

/// A block's spectrum for resolvents at many z: G = V·diag(λ)·W, R(z)^{J+1} = V·diag((z − λ)^{−(J+1)})·W.
#[derive(Clone, Debug)]
pub(crate) struct Spectrum {
    pub eig: Eig,
}

impl Spectrum {
    /// The spectrum of the d × d block generator G (`motion_core::eig`). Work: `eig`'s.
    pub(crate) fn of(g: &Mat) -> Result<(Spectrum, Work), EigError> {
        let (e, w) = eig(g)?;
        Ok((Spectrum { eig: e }, w))
    }

    /// ρ_i = 1/(z − λ_i) per eigenvalue: the resolvent's eigenvalues at z. Work: `DIVISION` + 2·`COMPLEX` each.
    pub(crate) fn rho(&self, z: C64) -> (Vec<C64>, Work) {
        let r: Vec<C64> = self.eig.values.iter().map(|&l| C64::ONE / (z - l)).collect();
        let w = Work((DIVISION + 2.0 * COMPLEX) * r.len() as f64);
        (r, w)
    }
}
