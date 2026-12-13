//! motion-core: the new motion solver's constants, complex numbers and dense linear algebra, eigen-decompositions
//! and exponentials, quadrature rules and special functions, the counter-based random streams and the counted work
//! (spec `10_core.md`). The crates above read these and implement none of them again (`01_principles.md` §3.1).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1).

pub mod alive;
pub mod parts;
pub mod trace;
pub mod units;

mod complex;
mod dense;
mod eig;
mod expm;
mod fastgl;
mod gmres;
mod quad;
mod random;
mod work;

pub use complex::C64;
pub use dense::{larger, smaller, Herm, Lu, Mat, Mat3, RMat, Singular, Vec3};
pub use eig::{eig, eig_blocks, eig_blocks_in, eig_blocks_no_kappa, eig_in, eig_no_kappa, eigh, kappa2_up, Eig, EigBlocks, EigError, EigOptions, EigScratch, Eigh};
pub use expm::{expm_eig, expmv};
pub use gmres::{gmres, gmres_left, Gmres, RealBlocks, Stop, Vector};
pub use quad::{gamma_lower, gamma_upper, gauss_legendre, ln_gamma, Chebyshev, Rule, GAUSS_LEGENDRE_NEWTON};
pub use random::{Purpose, Stream};
pub use work::{Work, COMPLEX, DIVISION, ELEMENTARY, MOVED};
