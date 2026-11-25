//! motion-core: the new motion solver's constants, complex numbers and dense linear algebra, eigen-decompositions
//! and exponentials, quadrature rules and special functions, the counter-based random streams and the counted work
//! (spec `10_core.md`). The crates above read these and implement none of them again (`01_principles.md` §3.1).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1).

// Skeleton: the bodies are `todo!()`; remove this line when the crate is implemented.
#![allow(dead_code, unused_variables)]

pub mod units;

mod complex;
mod dense;
mod eig;
mod expm;
mod fastgl;
mod quad;
mod random;
mod work;

pub use complex::C64;
pub use dense::{Herm, Lu, Mat, Mat3, RMat, Singular, Vec3};
pub use eig::{eig, eig_blocks, eigh, Eig, EigBlocks, EigError, Eigh};
pub use expm::{expm_eig, expmv};
pub use quad::{gamma_lower, gamma_upper, gauss_legendre, ln_gamma, Chebyshev, Rule};
pub use random::{Purpose, Stream};
pub use work::{Work, COMPLEX, DIVISION, ELEMENTARY, MOVED};
